"""Ewaluacja: Baseline (stałoczasowy program SUMO) vs agent RL na tym samym scenariuszu testowym."""

from __future__ import annotations

import argparse
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402
from agent import DQNAgent  # noqa: E402
from environment import TrafficLightEnv  # noqa: E402
from traffic_generator import generate_routes  # noqa: E402


def parse_tripinfo(path: Path) -> dict[str, float]:
    """Oblicza średni czas oczekiwania i stratę czasu z pliku ``tripinfo`` SUMO."""
    waits, losses = [], []
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "tripinfo":
            waits.append(float(el.get("waitingTime", 0.0)))
            losses.append(float(el.get("timeLoss", 0.0)))
            el.clear()
    return {"trip_wait": float(np.mean(waits)) if waits else 0.0,
            "trip_loss": float(np.mean(losses)) if losses else 0.0, "trips": float(len(waits))}


def run_episode(route_file: Path, agent: DQNAgent | None, name: str, use_gui: bool = False,
                gui_delay: int = 50, random_policy: bool = False) -> dict[str, Any]:
    """Uruchamia jeden przebieg i zwraca szeregi czasowe oraz metryki zbiorcze.

    ``agent=None`` i ``random_policy=False`` → baseline; ``random_policy=True`` → losowy wybór fazy
    (nieuczony „agent”); w pozostałych przypadkach steruje wytrenowany agent.
    """
    tripinfo = config.RESULTS_DIR / f"tripinfo_{name}.xml"
    env = TrafficLightEnv(use_gui=use_gui, agent_control=agent is not None or random_policy, route_file=route_file,
                          tripinfo_path=tripinfo, sumo_seed=config.TEST_SEED, gui_delay_ms=gui_delay)
    state, info = env.reset()
    series: dict[str, list[float]] = {k: [] for k in ("time", "queue", "mean_wait", "vehicles", "arrived")}
    done = False
    try:
        while not done:
            if random_policy:
                action = int(env.action_space.sample())
            else:
                action = agent.act(state, greedy=True) if agent is not None else 0
            state, _, term, trunc, info = env.step(action)
            done = term or trunc
            series["time"].append(info["sim_time"])
            series["queue"].append(info["queue"])
            series["mean_wait"].append(info["mean_wait"])
            series["vehicles"].append(info["vehicles"])
            series["arrived"].append(info["arrived"])
    finally:
        env.close()
    metrics = parse_tripinfo(tripinfo) if tripinfo.exists() else {"trip_wait": 0.0, "trip_loss": 0.0, "trips": 0.0}
    metrics.update({"avg_wait": float(np.mean(series["mean_wait"])), "max_queue": float(np.max(series["queue"])),
                    "avg_queue": float(np.mean(series["queue"])), "throughput": float(series["arrived"][-1])})
    return {"series": series, "metrics": metrics}


def improvement(base: float, new: float, higher_is_better: bool = False) -> float:
    """Procentowa poprawa względem baseline (dodatnia = lepiej)."""
    if base == 0:
        return 0.0
    diff = (new - base) if higher_is_better else (base - new)
    return 100.0 * diff / abs(base)


def print_table(base: dict[str, float], rl: dict[str, float]) -> None:
    """Wypisuje tabelę porównawczą w konsoli."""
    rows = [
        ("Średni czas oczekiwania (tripinfo) [s]", "trip_wait", False),
        ("Średnia strata czasu (tripinfo) [s]", "trip_loss", False),
        ("Średni skumulowany czas oczek. [s]", "avg_wait", False),
        ("Średnia kolejka [poj.]", "avg_queue", False),
        ("Maksymalna kolejka [poj.]", "max_queue", False),
        ("Przepustowość (pojazdy, które dojechały)", "throughput", True),
    ]
    print("\n" + "=" * 90)
    print(f"{'Metryka':<45}{'Baseline':>14}{'Agent RL':>14}{'Poprawa':>14}")
    print("-" * 90)
    for label, key, hib in rows:
        print(f"{label:<45}{base[key]:>14.2f}{rl[key]:>14.2f}{improvement(base[key], rl[key], hib):>13.1f}%")
    print("=" * 90)


def plot_comparison(base: dict[str, Any], rl: dict[str, Any], out: Path = config.EVAL_PLOT_PATH) -> None:
    """Zapisuje wykresy porównawcze szeregów czasowych."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    panels = [("queue", "Długość kolejki na wlotach [poj.]"), ("mean_wait", "Średni skumulowany czas oczekiwania [s]"),
              ("vehicles", "Liczba pojazdów w sieci"), ("arrived", "Skumulowana liczba pojazdów, które dojechały")]
    for ax, (key, title) in zip(axes.ravel(), panels):
        ax.plot(np.array(base["series"]["time"]) / 60, base["series"][key], label="Baseline (stałoczasowy)")
        ax.plot(np.array(rl["series"]["time"]) / 60, rl["series"][key], label="Agent RL (Double DQN)")
        ax.set_title(title)
        ax.set_xlabel("Czas symulacji [min]")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def load_agent(env_probe: TrafficLightEnv, model_path: Path) -> DQNAgent:
    """Tworzy agenta zgodnego ze środowiskiem i wczytuje wagi (epsilon = 0)."""
    agent = DQNAgent(env_probe.observation_space.shape[0], int(env_probe.action_space.n))
    agent.load(model_path)
    agent.epsilon = 0.0
    return agent


def main() -> None:
    """Punkt wejścia CLI."""
    config.setup_console()
    parser = argparse.ArgumentParser(description="Ewaluacja: Baseline vs Agent RL")
    parser.add_argument("--model", type=Path, default=config.BEST_MODEL_PATH)
    parser.add_argument("--gui", action="store_true", help="uruchom jedną politykę w sumo-gui (pokaz na żywo)")
    parser.add_argument("--policy", choices=["rl", "random", "baseline"], default="rl",
                        help="polityka w trybie --gui: wytrenowany agent, losowy (nieuczony) lub baseline SUMO")
    parser.add_argument("--compare-gui", action="store_true",
                        help="uruchom obok siebie dwa okna sumo-gui: losowy (nieuczony) vs wytrenowany agent RL")
    parser.add_argument("--reuse-routes", action="store_true", help="nie generuj ponownie pliku tras testowych")
    parser.add_argument("--length", type=int, default=None, help="skrócony czas epizodu [s] (do testów)")
    parser.add_argument("--delay", type=int, default=50, help="opóźnienie kroku w GUI [ms]")
    args = parser.parse_args()
    if args.length:
        config.EPISODE_LENGTH_S = args.length
    config.ensure_dirs()

    route_file = config.ROUTES_DIR / f"test_{config.TEST_SEED}.rou.xml"
    if not args.reuse_routes:
        generate_routes(config.TEST_SEED, config.TEST_PERIOD, end_time=config.EPISODE_LENGTH_S, output=route_file)
    print(f"[evaluate] Scenariusz testowy: seed={config.TEST_SEED}, okres={config.TEST_PERIOD} s -> {route_file.name}")

    if args.compare_gui:
        common = [sys.executable, str(Path(__file__).resolve()), "--gui", "--reuse-routes",
                  "--delay", str(args.delay), "--model", str(args.model)]
        if args.length:
            common += ["--length", str(args.length)]
        print("[evaluate] Uruchamiam dwa okna sumo-gui: losowy (nieuczony) i agent RL na tym samym ruchu...")
        procs = [subprocess.Popen(common + ["--policy", p]) for p in ("random", "rl")]
        for p in procs:
            p.wait()
        return

    if args.gui:
        agent = None
        if args.policy == "rl":
            agent = load_agent(TrafficLightEnv(), args.model)
            print(f"[evaluate] Wczytano model: {args.model}")
        names = {"rl": "agenta RL", "random": "polityki losowej (nieuczonej)", "baseline": "baseline SUMO"}
        print(f"[evaluate] Uruchamiam {names[args.policy]} w sumo-gui...")
        run_episode(route_file, agent, f"{args.policy}_gui", use_gui=True, gui_delay=args.delay,
                    random_policy=args.policy == "random")
        return

    agent = load_agent(TrafficLightEnv(), args.model)
    print(f"[evaluate] Wczytano model: {args.model}")

    print("[evaluate] Przebieg 1/2: Baseline (program stałoczasowy SUMO)...")
    base = run_episode(route_file, None, "baseline")
    print("[evaluate] Przebieg 2/2: Agent RL (epsilon = 0)...")
    rl = run_episode(route_file, agent, "rl")
    print_table(base["metrics"], rl["metrics"])
    plot_comparison(base, rl)
    print(f"[evaluate] Zapisano wykres: {config.EVAL_PLOT_PATH}")


if __name__ == "__main__":
    main()
