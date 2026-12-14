"""Środowisko ``gymnasium.Env`` sterujące główną sygnalizacją Placu Grunwaldzkiego (SUMO przez TraCI/libsumo)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import sumolib
from gymnasium import spaces

import config

GREEN_CHARS = "Gg"


def load_sumo_api(use_gui: bool) -> Any:
    """Zwraca ``traci`` (GUI) lub ``libsumo`` (bez GUI).

    ``libsumo`` ma te same funkcje co ``traci``, ale liczy symulację wewnątrz procesu Pythona, bez gniazda
    sieciowego, dzięki czemu jest ok. 4 razy szybsze i daje identyczne wyniki.
    """
    if not use_gui:
        saved = sys.path[:]
        # Kopia libsumo z katalogu instalacji SUMO (dodawana przez PYTHONPATH) nie ładuje się poza nim.
        sys.path[:] = [p for p in saved if not (Path(p) / "randomTrips.py").exists()]
        try:
            import libsumo
            return libsumo
        except ImportError:
            print("[environment] Brak libsumo, używam wolniejszego TraCI (pip install libsumo).")
        finally:
            sys.path[:] = saved
    import traci
    return traci


class TrafficLightEnv(gym.Env):
    """Środowisko jednej głównej sygnalizacji; pozostałe działają wg domyślnych programów SUMO.

    Agent jest pytany o decyzję tylko wtedy, gdy naprawdę może zmienić fazę: utrzymanie fazy trwa
    ``DELTA_TIME_S`` s, a zmiana obejmuje żółte (``YELLOW_TIME_S``) i całe minimalne zielone
    (``MIN_GREEN_TIME_S``). Kroki mają więc różną długość (``info["dt"]``), co uwzględnia dyskonto w agencie.
    Przy ``agent_control=False`` sygnalizacja pozostaje na programie stałoczasowym SUMO (baseline).
    """

    metadata = {"render_modes": []}

    def __init__(self, params: config.Params | None = None, use_gui: bool = False, agent_control: bool = True,
                 route_file: Path | None = None, tripinfo_path: Path | None = None, sumo_seed: int = 0,
                 gui_args: list[str] | None = None) -> None:
        super().__init__()
        self.params = params or config.Params()
        self.use_gui = use_gui
        self.agent_control = agent_control
        self.route_file = route_file
        self.tripinfo_path = tripinfo_path
        self.sumo_seed = sumo_seed
        self.gui_args = gui_args or []
        self.sumo = load_sumo_api(use_gui)
        self.tls_id = config.load_main_tls_id()

        # Geometria wyznaczana offline z pliku sieci (bez uruchamiania SUMO).
        net = sumolib.net.readNet(str(config.NET_PATH), withPrograms=True)
        tls = net.getTLS(self.tls_id)
        self.green_states = self._extract_green_states(tls)
        connections = [c for c in tls.getConnections() if c[0].allows("passenger")]
        lanes = {c[0].getID(): c[0] for c in connections}
        self.lane_ids: list[str] = sorted(lanes)
        self.lane_caps = np.array([max(1.0, lanes[l].getLength() / config.VEHICLE_LENGTH_M) for l in self.lane_ids],
                                  dtype=np.float32)
        self.inlets: list[str] = sorted({lane.getEdge().getID() for lane in lanes.values()})
        outs = {c[1].getEdge().getID(): c[1].getEdge() for c in connections}
        self.out_edges: list[str] = sorted(outs)
        self.out_caps = np.array([max(1.0, outs[e].getLength() * outs[e].getLaneNumber() / config.VEHICLE_LENGTH_M)
                                  for e in self.out_edges], dtype=np.float32)
        self.zone_edges = self._find_zone(net)

        # phase_serves[f, w] = jaka część relacji z wlotu w ma zielone w fazie f.
        links = [[c[2] for c in connections if c[0].getEdge().getID() == e] for e in self.inlets]
        self.phase_serves = np.array([[np.mean([s[i] in GREEN_CHARS for i in idx]) for idx in links]
                                      for s in self.green_states])

        self.n_phases = len(self.green_states)
        obs_dim = 2 * len(self.lane_ids) + 4 * len(self.inlets) + len(self.out_edges) + self.n_phases + 1
        self.observation_space = spaces.Box(0.0, 1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.n_phases)
        self._connected = False
        self._clear()

    # ------------------------------------------------------------------ geometria i fazy
    def _find_zone(self, net: Any) -> dict[str, float]:
        """Zwraca krawędzie (z długościami), którymi dojeżdża się do wlotów w promieniu ``ZONE_LENGTH_M``.

        Szukanie wstecz zatrzymuje się na innych sygnalizacjach i na samym głównym skrzyżowaniu: auta stojące
        przed innym światłem nie czekają na decyzję agenta.
        """
        zone = {e: float(net.getEdge(e).getLength()) for e in self.inlets}
        frontier = [(net.getEdge(e), float(net.getEdge(e).getLength())) for e in self.inlets]
        best: dict[str, float] = {}
        while frontier:
            edge, dist = frontier.pop()
            if dist >= config.ZONE_LENGTH_M:
                continue
            for up in edge.getIncoming():
                uid = up.getID()
                if uid in self.inlets or up.getTLS() is not None or best.get(uid, float("inf")) <= dist:
                    continue
                best[uid] = dist
                zone[uid] = float(up.getLength())
                frontier.append((up, dist + up.getLength()))
        return zone

    @staticmethod
    def _extract_green_states(tls: Any) -> list[str]:
        """Zwraca unikalne stany faz zielonych (z co najmniej jednym 'G/g' i bez żółtego) pierwszego programu."""
        programs = list(tls.getPrograms().values())
        if not programs:
            raise RuntimeError("Sygnalizacja nie ma programu faz.")
        states: list[str] = []
        for ph in programs[0].getPhases():
            s = ph.state
            if any(c in GREEN_CHARS for c in s) and "y" not in s.lower() and s not in states:
                states.append(s)
        if not states:
            raise RuntimeError("Nie znaleziono faz zielonych głównej sygnalizacji.")
        return states

    @staticmethod
    def _yellow_state(current: str, target: str) -> str:
        """Faza żółta: kierunki mające zielone w ``current`` i niemające w ``target`` otrzymują 'y'."""
        return "".join("y" if c in GREEN_CHARS and t not in GREEN_CHARS else c for c, t in zip(current, target))

    # ------------------------------------------------------------------ symulacja
    def _clear(self) -> None:
        self.current_phase = 0
        self.green_time = 0
        self._sim_time = 0
        self._arrived = 0
        self._teleports = 0
        self._cost_sum = 0.0                          # koszt od początku bieżącego kroku decyzyjnego
        self._queue_sum = 0.0
        self._total_cost = 0.0
        self.waits: dict[str, int] = {}               # auto -> łączny czas stania przed głównym skrzyżowaniem [s]
        self._cars: list[tuple[int, int, float]] = []  # (wlot, czas czekania, prędkość) aut obecnych w strefie
        self.red_time = np.zeros(len(self.inlets), dtype=int)  # jak długo na wlocie ktoś stoi bez zielonego [s]
        self._max_red = 0
        self._targets: dict[tuple[str, str], tuple[int, float] | None] = {}

    def _sumo_cmd(self) -> list[str]:
        cmd = [config.sumo_binary(self.use_gui), "-n", str(config.NET_PATH),
               "--step-length", "1", "--no-warnings", "true", "--no-step-log", "true",
               "--seed", str(self.sumo_seed), "--waiting-time-memory", "1000"]
        if self.route_file is not None:
            cmd += ["-r", str(self.route_file)]
        if self.tripinfo_path is not None:
            cmd += ["--tripinfo-output", str(self.tripinfo_path), "--tripinfo-output.write-unfinished", "true",
                    "--tripinfo-output.write-undeparted", "true"]
        if self.use_gui:
            cmd += ["--start", "true", "--quit-on-end", "true", *self.gui_args]
        return cmd

    def _target(self, vehicle: str, edge: str) -> tuple[int, float] | None:
        """Zwraca ``(indeks wlotu, odległość od końca krawędzi do linii zatrzymania)`` dla auta na ``edge``.

        Kierunek wynika z trasy pojazdu. ``None`` oznacza, że auto nie jedzie przez główne skrzyżowanie.
        """
        key = (vehicle, edge)
        if key not in self._targets:
            route = self.sumo.vehicle.getRoute(vehicle)
            dist, found = 0.0, None
            for e in route[max(0, self.sumo.vehicle.getRouteIndex(vehicle)):]:
                if e not in self.zone_edges:
                    break
                dist += self.zone_edges[e]
                if e in self.inlets:
                    found = (self.inlets.index(e), dist - self.zone_edges[edge])
                    break
            self._targets[key] = found
        return self._targets[key]

    def _scan_zone(self) -> None:
        """Aktualizuje listę aut w strefie, ich czasy czekania i koszt bieżącej sekundy."""
        veh = self.sumo.vehicle
        self._cars = []
        for edge, length in self.zone_edges.items():
            for v in self.sumo.edge.getLastStepVehicleIDs(edge):
                target = self._target(v, edge)
                if target is None or target[1] + length - veh.getLanePosition(v) > config.ZONE_LENGTH_M:
                    continue
                speed = veh.getSpeed(v)
                self.waits[v] = self.waits.get(v, 0) + (speed < config.STOP_SPEED_MPS)
                self._cars.append((target[0], self.waits[v], speed))
        blocked = self.phase_serves[self.current_phase] == 0
        standing = np.zeros(len(self.inlets), dtype=bool)
        standing[[i for i, _, speed in self._cars if speed < config.STOP_SPEED_MPS]] = True
        self.red_time = np.where(blocked & standing, self.red_time + 1, 0)
        self._max_red = max(self._max_red, int(self.red_time.max()))
        cost = sum(self.car_cost(w) for _, w, _ in self._cars)
        self._cost_sum += cost
        self._total_cost += cost
        self._queue_sum += self._queue()

    def _simulate(self, seconds: int) -> None:
        for _ in range(seconds):
            self.sumo.simulationStep()
            self._sim_time += 1
            self._arrived += self.sumo.simulation.getArrivedNumber()
            self._teleports += self.sumo.simulation.getStartingTeleportNumber()
            self._scan_zone()

    # ------------------------------------------------------------------ API gymnasium
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None
              ) -> tuple[np.ndarray, dict[str, Any]]:
        """Restartuje SUMO (opcjonalnie z nowym plikiem tras ``options['route_file']``)."""
        super().reset(seed=seed)
        options = options or {}
        if "route_file" in options:
            self.route_file = Path(options["route_file"])
        if "sumo_seed" in options:
            self.sumo_seed = int(options["sumo_seed"])
        self.close()
        self.sumo.start(self._sumo_cmd())
        self._connected = True
        self._clear()
        if self.agent_control:
            self.sumo.trafficlight.setRedYellowGreenState(self.tls_id, self.green_states[0])
        self._simulate(config.MIN_GREEN_TIME_S)
        self.green_time = config.MIN_GREEN_TIME_S
        self._cost_sum = 0.0
        return self._observe(), self._info(switched=False, dt=config.MIN_GREEN_TIME_S)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Wykonuje jeden krok decyzyjny. Zwraca ``(obs, reward, terminated, truncated, info)``."""
        action = int(action)
        switched = self.agent_control and action != self.current_phase
        start = self._sim_time
        self._cost_sum = 0.0
        if switched:
            current, target = self.green_states[self.current_phase], self.green_states[action]
            self.sumo.trafficlight.setRedYellowGreenState(self.tls_id, self._yellow_state(current, target))
            self._simulate(config.YELLOW_TIME_S)
            self.sumo.trafficlight.setRedYellowGreenState(self.tls_id, target)
            self.current_phase, self.green_time = action, 0
        green = config.MIN_GREEN_TIME_S if switched else config.DELTA_TIME_S
        self._simulate(green)
        self.green_time += green

        reward = (-self.params.reward_scale * self._cost_sum / config.DELTA_TIME_S
                  - self.params.switch_penalty * float(switched))
        truncated = (self._sim_time >= config.EPISODE_LENGTH_S
                     or self.sumo.simulation.getMinExpectedNumber() <= 0)
        return self._observe(), float(reward), False, bool(truncated), self._info(switched, self._sim_time - start)

    def close(self) -> None:
        """Zamyka symulację SUMO."""
        if self._connected:
            try:
                self.sumo.close()
            except Exception:  # noqa: BLE001
                pass
            self._connected = False

    # ------------------------------------------------------------------ koszt, obserwacja i metryki
    def car_cost(self, wait: float) -> float:
        """Koszt jednego auta w jednej sekundzie: rośnie ponadliniowo z czasem czekania."""
        return 1.0 + (min(wait, config.WAIT_CAP_S) / self.params.wait_threshold_s) ** self.params.wait_exponent

    def inlet_costs(self) -> np.ndarray:
        """Suma kosztów aut oczekujących na każdym wlocie."""
        costs = np.zeros(len(self.inlets))
        for inlet, wait, _ in self._cars:
            costs[inlet] += self.car_cost(wait)
        return costs

    def overdue_phase(self, limit_s: float) -> int | None:
        """Faza obsługująca wlot, na którym auta najdłużej stoją bez zielonego, jeśli trwa to ponad ``limit_s``."""
        inlet = int(self.red_time.argmax())
        return int(self.phase_serves[:, inlet].argmax()) if self.red_time[inlet] > limit_s else None

    def _queue(self) -> int:
        return sum(speed < config.STOP_SPEED_MPS for _, _, speed in self._cars)

    def _observe(self) -> np.ndarray:
        """Buduje wektor stanu (wszystkie cechy w [0, 1])."""
        lane = self.sumo.lane
        halted = np.array([lane.getLastStepHaltingNumber(l) for l in self.lane_ids], dtype=np.float32)
        present = np.array([lane.getLastStepVehicleNumber(l) for l in self.lane_ids], dtype=np.float32)
        n = len(self.inlets)
        stopped, moving, longest = np.zeros(n), np.zeros(n), np.zeros(n)
        for inlet, wait, speed in self._cars:
            if speed < config.STOP_SPEED_MPS:
                stopped[inlet] += 1
            else:
                moving[inlet] += 1
            longest[inlet] = max(longest[inlet], wait)
        out = np.array([self.sumo.edge.getLastStepVehicleNumber(e) for e in self.out_edges], dtype=np.float32)
        one_hot = np.zeros(self.n_phases, dtype=np.float32)
        one_hot[self.current_phase] = 1.0
        # Pierwiastek i logarytm rozciągają małe wartości, żeby sieć odróżniała np. 10 s od 40 s czekania.
        return np.clip(np.concatenate([
            halted / self.lane_caps, present / self.lane_caps,
            stopped / config.QUEUE_NORM, moving / config.QUEUE_NORM,
            np.sqrt(longest / config.WAIT_CAP_S),
            np.log1p(self.inlet_costs()) / np.log1p(config.QUEUE_NORM * self.car_cost(config.WAIT_CAP_S)),
            out / self.out_caps,
            one_hot, [self.green_time / config.MAX_GREEN_NORM_S],
        ]), 0.0, 1.0).astype(np.float32)

    def _info(self, switched: bool, dt: int) -> dict[str, Any]:
        return {
            "sim_time": self._sim_time, "dt": dt, "queue": self._queue(),
            "longest_wait": max((w for _, w, _ in self._cars), default=0),
            "vehicles": self.sumo.vehicle.getIDCount(), "arrived": self._arrived, "switched": switched,
        }

    def episode_metrics(self) -> dict[str, float]:
        """Metryki epizodu liczone po wszystkich autach, które pojawiły się przed głównym skrzyżowaniem."""
        waits = np.array(list(self.waits.values()) or [0])
        seconds = max(1, self._sim_time)
        return {
            "mean_wait": float(waits.mean()), "p95_wait": float(np.percentile(waits, 95)),
            "max_wait": float(waits.max()), "mean_queue": self._queue_sum / seconds,
            "arrived": float(self._arrived), "teleports": float(self._teleports),
            "mean_cost": self._total_cost / seconds,
            # Program SUMO zmienia fazy poza środowiskiem, więc dla niego ta metryka nie jest znana.
            "max_red": float(self._max_red) if self.agent_control else float("nan"),
        }
