"""Środowisko ``gymnasium.Env`` sterujące główną sygnalizacją Placu Grunwaldzkiego przez TraCI (SUMO)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import sumolib
import traci
from gymnasium import spaces

import config

GREEN_CHARS = "Gg"


class TrafficLightEnv(gym.Env):
    """Środowisko jednej głównej sygnalizacji; pozostałe sygnalizacje działają wg domyślnych programów SUMO.

    Krok decyzyjny trwa ``DELTA_TIME_S`` s zielonego. Gdy agent wybiera inną fazę niż bieżąca, środowisko
    najpierw wymusza fazę żółtą (``YELLOW_TIME_S`` s) dla kierunków tracących zielone, a następnie włącza
    docelową fazę zieloną. Zmiana jest możliwa dopiero po upływie ``MIN_GREEN_TIME_S`` s zielonego.
    Przy ``agent_control=False`` sygnalizacja pozostaje na programie stałoczasowym SUMO (baseline).
    """

    metadata = {"render_modes": []}

    def __init__(self, use_gui: bool = False, agent_control: bool = True, route_file: Path | None = None,
                 tripinfo_path: Path | None = None, sumo_seed: int = 0, gui_delay_ms: int = 0) -> None:
        super().__init__()
        self.use_gui = use_gui
        self.agent_control = agent_control
        self.route_file = route_file
        self.tripinfo_path = tripinfo_path
        self.sumo_seed = sumo_seed
        self.gui_delay_ms = gui_delay_ms
        self.tls_id = config.load_main_tls_id()

        # Wymiary wyznaczane offline z pliku sieci (bez uruchamiania SUMO).
        net = sumolib.net.readNet(str(config.NET_PATH), withPrograms=True)
        tls = net.getTLS(self.tls_id)
        self.green_states = self._extract_green_states(tls)
        lanes = {c[0].getID(): c[0] for c in tls.getConnections() if c[0].allows("passenger")}
        self.lane_ids: list[str] = sorted(lanes)
        self.lane_caps = np.array([max(1.0, lanes[l].getLength() / config.VEHICLE_LENGTH_M) for l in self.lane_ids],
                                  dtype=np.float32)
        self.lane_vmax = np.array([max(1.0, lanes[l].getSpeed()) for l in self.lane_ids], dtype=np.float32)
        self.n_lanes = len(self.lane_ids)
        self.n_phases = len(self.green_states)

        obs_dim = 3 * self.n_lanes + self.n_phases + 1
        self.observation_space = spaces.Box(0.0, 1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.n_phases)

        self._connected = False
        self._current_phase = 0
        self._current_state = self.green_states[0]
        self._green_time = 0
        self._sim_time = 0
        self._arrived = 0
        self._wait_sum = 0.0
        self._metric_steps = 0

    # ------------------------------------------------------------------ pomocnicze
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

    def _yellow_state(self, current: str, target: str) -> str:
        """Faza żółta: kierunki mające zielone w ``current`` i niemające w ``target`` otrzymują 'y'."""
        return "".join("y" if c in GREEN_CHARS and t not in GREEN_CHARS else c for c, t in zip(current, target))

    def _read_logic_states(self) -> list[str]:
        """Odczytuje fazy zielone z działającego SUMO (``getAllProgramLogics``) i sprawdza zgodność z siecią."""
        logics = traci.trafficlight.getAllProgramLogics(self.tls_id)
        current_prog = traci.trafficlight.getProgram(self.tls_id)
        logic = next((l for l in logics if l.programID == current_prog), logics[0])
        states: list[str] = []
        for ph in logic.phases:
            if any(c in GREEN_CHARS for c in ph.state) and "y" not in ph.state.lower() and ph.state not in states:
                states.append(ph.state)
        return states

    def _sumo_cmd(self) -> list[str]:
        cmd = [config.sumo_binary(self.use_gui), "-n", str(config.NET_PATH),
               "--step-length", "1", "--no-warnings", "true", "--no-step-log", "true",
               "--seed", str(self.sumo_seed), "--waiting-time-memory", "1000"]
        if self.route_file is not None:
            cmd += ["-r", str(self.route_file)]
        if self.tripinfo_path is not None:
            cmd += ["--tripinfo-output", str(self.tripinfo_path)]
        if self.use_gui:
            cmd += ["--start", "true", "--quit-on-end", "true", "--delay", str(self.gui_delay_ms)]
        return cmd

    def _simulate(self, seconds: int) -> None:
        for _ in range(seconds):
            traci.simulationStep()
            self._sim_time += 1
            self._arrived += traci.simulation.getArrivedNumber()
        self._green_time += seconds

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
        traci.start(self._sumo_cmd(), port=sumolib.miscutils.getFreeSocketPort())
        self._connected = True

        if self._read_logic_states() != self.green_states:
            raise RuntimeError("Fazy zielone z TraCI różnią się od odczytanych z pliku sieci.")
        self._sim_time = 0
        self._arrived = 0
        self._wait_sum = 0.0
        self._metric_steps = 0
        self._current_phase = 0
        self._current_state = self.green_states[0]
        self._green_time = 0
        if self.agent_control:
            traci.trafficlight.setRedYellowGreenState(self.tls_id, self._current_state)
        return self._observe(), self._info(switched=False)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Wykonuje jeden krok decyzyjny. Zwraca ``(obs, reward, terminated, truncated, info)``."""
        switched = False
        if self.agent_control:
            action = int(action)
            if action != self._current_phase and self._green_time >= config.MIN_GREEN_TIME_S:
                target = self.green_states[action]
                traci.trafficlight.setRedYellowGreenState(
                    self.tls_id, self._yellow_state(self._current_state, target))
                self._simulate(config.YELLOW_TIME_S)
                traci.trafficlight.setRedYellowGreenState(self.tls_id, target)
                self._current_phase, self._current_state = action, target
                self._green_time = 0
                switched = True
        self._simulate(config.DELTA_TIME_S)

        obs = self._observe()
        info = self._info(switched)
        reward = -config.REWARD_SCALE * (config.REWARD_W_QUEUE * info["queue"]
                                         + config.REWARD_W_WAIT * info["lane_wait"]
                                         + config.REWARD_W_SWITCH * float(switched))
        self._wait_sum += info["mean_wait"]
        self._metric_steps += 1
        truncated = self._sim_time >= config.EPISODE_LENGTH_S or traci.simulation.getMinExpectedNumber() <= 0
        return obs, float(reward), False, bool(truncated), info

    def close(self) -> None:
        """Zamyka połączenie TraCI i proces SUMO."""
        if self._connected:
            try:
                traci.close()
            except Exception:  # noqa: BLE001
                pass
            self._connected = False

    # ------------------------------------------------------------------ obserwacje i metryki
    def _lane_stats(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = np.array([traci.lane.getLastStepHaltingNumber(l) for l in self.lane_ids], dtype=np.float32)
        w = np.array([traci.lane.getWaitingTime(l) for l in self.lane_ids], dtype=np.float32)
        v = np.array([traci.lane.getLastStepMeanSpeed(l) for l in self.lane_ids], dtype=np.float32)
        return q, w, v

    def _observe(self) -> np.ndarray:
        q, w, v = self._lane_stats()
        one_hot = np.zeros(self.n_phases, dtype=np.float32)
        one_hot[self._current_phase] = 1.0
        t = min(self._green_time / config.MAX_GREEN_NORM_S, 1.0)
        obs = np.concatenate([
            np.clip(q / self.lane_caps, 0.0, 1.0),
            np.clip(w / config.WAIT_NORM_S, 0.0, 1.0),
            np.clip(v / self.lane_vmax, 0.0, 1.0),
            one_hot, np.array([t], dtype=np.float32),
        ]).astype(np.float32)
        return obs

    def _info(self, switched: bool) -> dict[str, Any]:
        q, w, _ = self._lane_stats()
        ids = traci.vehicle.getIDList()
        mean_wait = float(np.mean([traci.vehicle.getAccumulatedWaitingTime(i) for i in ids])) if ids else 0.0
        return {
            "sim_time": self._sim_time, "queue": float(q.sum()), "lane_wait": float(w.sum()),
            "mean_wait": mean_wait, "vehicles": len(ids), "arrived": self._arrived,
            "phase": self._current_phase, "switched": switched,
        }

    @property
    def mean_wait_episode(self) -> float:
        """Średni (po krokach) czas oczekiwania pojazdów w bieżącym epizodzie."""
        return self._wait_sum / max(1, self._metric_steps)
