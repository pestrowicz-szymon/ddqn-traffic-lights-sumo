"""Środowisko wieloagentowe: wszystkie sygnalizacje w wycinku mapy, każda sterowana przez osobnego agenta.

Skrzyżowania podejmują decyzje w różnych chwilach (utrzymanie fazy trwa 5 s, zmiana 13 s), więc zamiast jednego
``step()`` środowisko działa zdarzeniowo: ``advance()`` przesuwa symulację do chwili, w której co najmniej jedno
skrzyżowanie czeka na decyzję, a ``act()`` przekazuje decyzję pojedynczego skrzyżowania.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import sumolib

import config
from environment import GREEN_CHARS, TrafficLightEnv, load_sumo_api

_ROAD, _POSITION, _SPEED = 0x50, 0x56, 0x40  # kody zmiennych TraCI: krawędź, pozycja na pasie, prędkość


class Junction:
    """Jedna sterowana sygnalizacja: geometria (stała) i bieżący stan.

    Relacja to para (krawędź wlotowa, krawędź wylotowa), np. "z zachodu w lewo".
    """

    def __init__(self, tls: Any) -> None:
        self.id: str = tls.getID()
        self.green_states = TrafficLightEnv._extract_green_states(tls)
        self.n_phases = len(self.green_states)
        links: dict[tuple[str, str], list[int]] = {}
        outs: dict[str, Any] = {}
        ends: list[tuple[float, float]] = []
        for lane_in, lane_out, index in tls.getConnections():
            if lane_in.allows("passenger"):
                links.setdefault((lane_in.getEdge().getID(), lane_out.getEdge().getID()), []).append(index)
                outs[lane_out.getEdge().getID()] = lane_out.getEdge()
                ends.append(lane_in.getShape()[-1])
        self.position = tuple(np.mean(ends, axis=0))
        self.moves = {m: i for i, m in enumerate(sorted(links))}
        self.n_moves = len(self.moves)
        self.phase_serves = np.array([[any(s[i] in GREEN_CHARS for i in links[m]) for m in self.moves]
                                      for s in self.green_states])
        self.out_edges = sorted(outs)
        self.out_caps = np.array([max(1.0, outs[e].getLength() * outs[e].getLaneNumber() / config.VEHICLE_LENGTH_M)
                                  for e in self.out_edges])
        self.move_out = np.array([self.out_edges.index(out) for _, out in self.moves])
        self.neighbours: list[int] = []
        self.reset()

    def reset(self) -> None:
        """Zeruje stan przed nowym epizodem."""
        self.phase = 0
        self.green_since = 0                       # chwila zapalenia obecnego zielonego
        self.ready_at = config.MIN_GREEN_TIME_S    # kiedy wolno podjąć następną decyzję
        self.target: int | None = None             # faza, na którą trwa właśnie zmiana (żółte)
        self.total_cost = 0.0                      # koszt od początku epizodu
        self.switches = 0
        self.red_time = np.zeros(self.n_moves, dtype=int)  # jak długo na relacji ktoś stoi bez zielonego [s]
        self.max_red = 0
        self.clear_cars()

    def clear_cars(self) -> None:
        """Czyści listę aut przed kolejną sekundą symulacji."""
        self.cars: list[tuple[int, int, float]] = []  # (relacja, czas czekania, prędkość) aut w strefie
        self.far = [[0] * self.n_moves, [0] * self.n_moves]  # auta nadjeżdżające spoza strefy: bliżej, dalej

    def overdue_phase(self) -> int | None:
        """Faza dla relacji, na której auta stoją bez zielonego ponad ``MAX_RED_S`` (lub ``None``)."""
        move = int(self.red_time.argmax())
        return int(self.phase_serves[:, move].argmax()) if self.red_time[move] > config.MAX_RED_S else None


class NetworkEnv:
    """Symulacja SUMO, w której agenci sterują podanymi skrzyżowaniami (domyślnie wszystkimi)."""

    def __init__(self, params: config.Params | None = None, route_file: Path | None = None, sumo_seed: int = 0,
                 tripinfo_path: Path | None = None, controlled: list[str] | None = None, cooperative: bool = False,
                 fixed_program: bool = False, program_file: Path | None = None,
                 use_gui: bool = False, gui_args: list[str] | None = None) -> None:
        self.params = params or config.Params()
        self.route_file, self.sumo_seed, self.tripinfo_path = route_file, sumo_seed, tripinfo_path
        self.cooperative = cooperative
        self.fixed_program = fixed_program  # światła zostają na programie SUMO, środowisko tylko mierzy koszty
        self.program_file = program_file    # inne programy świateł niż zapisane w sieci (np. dostrojone do ruchu)
        self.use_gui, self.gui_args = use_gui, gui_args or []
        self.sumo = load_sumo_api(use_gui)
        net = sumolib.net.readNet(str(config.NET_PATH), withPrograms=True)
        junctions = [Junction(tls) for tls in net.getTrafficLights()]
        # Sygnalizacja z jedną fazą zieloną nie ma czym sterować, więc zostaje na programie SUMO.
        self.junctions = [j for j in junctions if j.n_phases > 1 and (controlled is None or j.id in controlled)]
        self.lengths = {e.getID(): float(e.getLength()) for e in net.getEdges()}
        self.inlet_of = {inlet: k for k, j in enumerate(self.junctions) for inlet, _ in j.moves}
        self._all_inlets = {inlet for j in junctions for inlet, _ in j.moves}
        self._find_neighbours(net)
        waits = np.arange(int(config.WAIT_CAP_S) + 1)
        self._cost = (1.0 + (waits / self.params.wait_threshold_s) ** self.params.wait_exponent).tolist()
        self._connected = False
        self._clear()

    # ------------------------------------------------------------------ geometria
    def _find_neighbours(self, net: Any) -> None:
        """Sąsiedzi: skrzyżowania, między którymi można przejechać bez mijania innych świateł."""
        pairs: set[tuple[int, int]] = set()
        for k, j in enumerate(self.junctions):
            frontier, seen = [(e, self.lengths[e]) for e in j.out_edges], set(j.out_edges)
            while frontier:
                edge, dist = frontier.pop()
                if edge in self._all_inlets:
                    other = self.inlet_of.get(edge)
                    if other is not None and other != k:
                        pairs |= {(k, other), (other, k)}
                    continue
                for nxt in net.getEdge(edge).getOutgoing():
                    nid = nxt.getID()
                    if nid not in seen and dist < config.NEIGHBOUR_RANGE_M:
                        seen.add(nid)
                        frontier.append((nid, dist + self.lengths[nid]))
        for k, j in enumerate(self.junctions):
            j.neighbours = sorted(b for a, b in pairs if a == k)

    # ------------------------------------------------------------------ symulacja
    def _clear(self) -> None:
        self.time = 0
        self.waits: dict[str, tuple[int, int]] = {}  # auto -> (skrzyżowanie, czas stania przed nim [s])
        self._targets: dict[tuple[str, str], tuple[int, int, float] | None] = {}
        self.teleports = 0
        for j in self.junctions:
            j.reset()

    def _command(self) -> list[str]:
        cmd = [config.sumo_binary(self.use_gui), "-n", str(config.NET_PATH), "-r", str(self.route_file),
               "--step-length", "1", "--no-warnings", "true", "--no-step-log", "true", "--seed", str(self.sumo_seed)]
        if self.tripinfo_path is not None:
            cmd += ["--tripinfo-output", str(self.tripinfo_path), "--tripinfo-output.write-unfinished", "true",
                    "--tripinfo-output.write-undeparted", "true"]
        if self.program_file is not None:
            cmd += ["-a", str(self.program_file)]
        if self.use_gui:
            cmd += ["--start", "true", "--quit-on-end", "true", *self.gui_args]
        return cmd

    def reset(self) -> None:
        """Uruchamia symulację od początku."""
        self.close()
        self.sumo.start(self._command())
        self._connected = True
        self._clear()
        for j in self.junctions if not self.fixed_program else []:
            self.sumo.trafficlight.setRedYellowGreenState(j.id, j.green_states[0])

    def close(self) -> None:
        """Zamyka symulację."""
        if self._connected:
            try:
                self.sumo.close()
            except Exception:  # noqa: BLE001
                pass
            self._connected = False

    def _target(self, vehicle: str, edge: str) -> tuple[int, int, float] | None:
        """Najbliższe światła na trasie auta: ``(skrzyżowanie, relacja, odległość od końca krawędzi do świateł)``."""
        route = self.sumo.vehicle.getRoute(vehicle)
        start, dist = max(0, self.sumo.vehicle.getRouteIndex(vehicle)), 0.0
        for i in range(start, len(route) - 1):
            e = route[i]
            if i > start:
                dist += self.lengths[e]
            if e in self._all_inlets:
                k = self.inlet_of.get(e)
                if k is None:
                    return None
                move = self.junctions[k].moves.get((e, route[i + 1]))
                return None if move is None else (k, move, dist)
            if dist > config.NEIGHBOUR_RANGE_M:
                return None
        return None

    def _scan(self) -> None:
        """Przypisuje każde auto do najbliższych świateł na jego trasie i dolicza koszt bieżącej sekundy."""
        for j in self.junctions:
            j.clear_cars()
        near, middle = config.ZONE_LENGTH_M, 2 * config.ZONE_LENGTH_M
        for v, data in self.sumo.vehicle.getAllSubscriptionResults().items():
            edge = data[_ROAD]
            if edge not in self.lengths:  # wnętrze skrzyżowania
                continue
            key = (v, edge)
            if key not in self._targets:
                self._targets[key] = self._target(v, edge)
            target = self._targets[key]
            if target is None:
                continue
            k, move, rest = target
            dist = rest + self.lengths[edge] - data[_POSITION]
            if dist > near:
                self.junctions[k].far[dist > middle][move] += 1
                continue
            owner, wait = self.waits.get(v, (k, 0))
            wait = (wait if owner == k else 0) + (data[_SPEED] < config.STOP_SPEED_MPS)
            self.waits[v] = (k, wait)
            self.junctions[k].cars.append((move, wait, data[_SPEED]))
        cap = len(self._cost) - 1
        for j in self.junctions:
            j.total_cost += sum(self._cost[min(w, cap)] for _, w, _ in j.cars)
            standing = np.zeros(j.n_moves, dtype=bool)
            standing[[m for m, _, speed in j.cars if speed < config.STOP_SPEED_MPS]] = True
            j.red_time = np.where(standing & ~j.phase_serves[j.phase], j.red_time + 1, 0)
            j.max_red = max(j.max_red, int(j.red_time.max()))

    def advance(self) -> tuple[list[int], bool]:
        """Symuluje do najbliższej decyzji. Zwraca ``(skrzyżowania czekające na decyzję, czy koniec epizodu)``."""
        while True:
            self.sumo.simulationStep()
            self.time += 1
            for v in self.sumo.simulation.getDepartedIDList():
                self.sumo.vehicle.subscribe(v, [_ROAD, _POSITION, _SPEED])
            self.teleports += self.sumo.simulation.getStartingTeleportNumber()
            self._scan()
            for j in self.junctions:
                if j.target is not None and self.time - j.green_since >= config.YELLOW_TIME_S:
                    self.sumo.trafficlight.setRedYellowGreenState(j.id, j.green_states[j.target])
                    j.phase, j.target, j.green_since = j.target, None, self.time
            if self.time >= config.EPISODE_LENGTH_S or self.sumo.simulation.getMinExpectedNumber() <= 0:
                return list(range(len(self.junctions))), True
            ready = [k for k, j in enumerate(self.junctions) if self.time >= j.ready_at]
            if ready:
                return ready, False

    def act(self, k: int, action: int) -> None:
        """Przekazuje decyzję skrzyżowania ``k``: utrzymanie fazy (5 s) albo zmiana (3 s żółtego + 10 s zielonego)."""
        j = self.junctions[k]
        if action == j.phase:
            j.ready_at = self.time + config.DELTA_TIME_S
            return
        yellow = TrafficLightEnv._yellow_state(j.green_states[j.phase], j.green_states[action])
        self.sumo.trafficlight.setRedYellowGreenState(j.id, yellow)
        j.target, j.green_since = action, self.time  # do zapalenia zielonego green_since oznacza początek żółtego
        j.ready_at = self.time + config.YELLOW_TIME_S + config.MIN_GREEN_TIME_S
        j.switches += 1

    # ------------------------------------------------------------------ obserwacja
    def move_costs(self, k: int) -> np.ndarray:
        """Suma kosztów aut oczekujących na każdej relacji skrzyżowania ``k``."""
        j, cap = self.junctions[k], len(self._cost) - 1
        costs = np.zeros(j.n_moves)
        for move, wait, _ in j.cars:
            costs[move] += self._cost[min(wait, cap)]
        return costs

    def exit_occupancy(self, k: int) -> np.ndarray:
        """Zapełnienie odcinków wylotowych skrzyżowania ``k`` (0 = pusty, 1 = pełny)."""
        j = self.junctions[k]
        return np.array([self.sumo.edge.getLastStepVehicleNumber(e) for e in j.out_edges]) / j.out_caps

    def _summary(self, k: int) -> list[float]:
        """Skrót sytuacji na skrzyżowaniu, przekazywany sąsiadom."""
        j = self.junctions[k]
        phase = [0.0] * config.MAX_PHASES
        phase[j.phase if j.target is None else j.target] = 1.0
        stopped = sum(speed < config.STOP_SPEED_MPS for _, _, speed in j.cars)
        cost = float(self.move_costs(k).sum())
        return [*phase, min(1.0, (self.time - j.green_since) / config.MAX_GREEN_NORM_S),
                min(1.0, stopped / (2 * config.QUEUE_NORM)),
                min(1.0, np.log1p(cost) / np.log1p(config.QUEUE_NORM * self._cost[-1]))]

    def observe(self, k: int) -> np.ndarray:
        """Stan skrzyżowania ``k`` (cechy w [0, 1]).

        Lokalnie: auta, czasy czekania i koszt na każdej relacji, zapełnienie wylotów, faza. Przy ``cooperative``
        dodatkowo auta nadjeżdżające z dalszej odległości oraz faza, kolejka i koszt u każdego sąsiada.
        """
        j = self.junctions[k]
        stopped, moving, longest = np.zeros(j.n_moves), np.zeros(j.n_moves), np.zeros(j.n_moves)
        for move, wait, speed in j.cars:
            if speed < config.STOP_SPEED_MPS:
                stopped[move] += 1
            else:
                moving[move] += 1
            longest[move] = max(longest[move], wait)
        phase = np.zeros(j.n_phases)
        phase[j.phase] = 1.0
        parts = [np.sqrt(stopped / config.QUEUE_NORM), np.sqrt(moving / config.QUEUE_NORM),
                 np.sqrt(longest / config.WAIT_CAP_S), j.red_time / config.MAX_RED_S,
                 np.log1p(self.move_costs(k)) / np.log1p(config.QUEUE_NORM * self._cost[-1]),
                 self.exit_occupancy(k), phase, [(self.time - j.green_since) / config.MAX_GREEN_NORM_S]]
        if self.cooperative:
            parts += [np.sqrt(np.array(f) / config.QUEUE_NORM) for f in j.far]
            parts += [self._summary(n) for n in j.neighbours]
        return np.clip(np.concatenate(parts), 0.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------ sterowanie bez uczenia
    def heuristic_action(self, k: int) -> int:
        """Reguła: zielone dostaje faza, która obsługuje auta o największym koszcie i ma dokąd je wypuścić.

        Zmiana następuje tylko przy wyraźnej przewadze (50%), żeby nie tracić czasu na ciągłe żółte.
        """
        j = self.junctions[k]
        free = self.exit_occupancy(k)[j.move_out] < config.EXIT_FULL
        scores = j.phase_serves @ (self.move_costs(k) * free)
        best = int(scores.argmax())
        return best if scores[best] > 1.5 * scores[j.phase] + 1.0 else j.phase
