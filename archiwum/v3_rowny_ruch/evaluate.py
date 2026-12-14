"""Ewaluacja: porównanie polityk sterowania (losowa, program SUMO, heurystyka, stary RL, nowy RL) i podgląd w GUI."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402
from agent import DQNAgent, QNetwork  # noqa: E402
from environment import TrafficLightEnv  # noqa: E402
from traffic_generator import scenario  # noqa: E402

Policy = Callable[[TrafficLightEnv, np.ndarray], int]

LABELS: dict[str, str] = {"random": "Losowy", "baseline": "Program SUMO", "heuristic": "Heurystyka",
                          "rl_v1": "Stary RL", "rl": "Nowy RL"}
COLORS: dict[str, str] = {"random": "#9a9a9a", "baseline": "#4c78a8", "heuristic": "#e0a030",
                          "rl_v1": "#b279a2", "rl": "#2a9d5c"}
# Metryki składające się na ocenę J (wszystkie: im mniej, tym lepiej).
SCORE_METRICS: dict[str, str] = {"mean_wait": "Średni czas czekania [s]", "p95_wait": "95. percentyl czekania [s]",
                                 "max_wait": "Najdłuższe czekanie [s]", "net_loss": "Strata czasu w sieci [s/auto]"}


# ---------------------------------------------------------------------- polityki
def baseline_policy(env: TrafficLightEnv, state: np.ndarray) -> int:
    """Program stałoczasowy SUMO: akcja jest ignorowana, bo środowisko działa z ``agent_control=False``."""
    return 0


def heuristic_policy(env: TrafficLightEnv, state: np.ndarray) -> int:
    """Reguła bez uczenia: zielone dostaje faza obsługująca auta o największym łącznym koszcie.

    Zmiana następuje tylko przy wyraźnej przewadze (20%), żeby nie tracić czasu na ciągłe żółte.
    """
    scores = env.phase_serves @ env.inlet_costs()
    best = int(scores.argmax())
    return best if scores[best] > 1.2 * scores[env.current_phase] + 1.0 else env.current_phase


def with_red_limit(policy: Policy) -> Policy:
    """Dodaje regułę bezpieczeństwa: wlot, na którym auta stoją bez zielonego ponad ``MAX_RED_S``, ma pierwszeństwo.

    Przy normalnym ruchu prawie nigdy nie działa. Bez niej agent w całkowicie zakorkowanej sieci (stan niewidziany
    w treningu) potrafił utknąć na jednej fazie na kilkadziesiąt minut.
    """
    def act(env: TrafficLightEnv, state: np.ndarray) -> int:
        overdue = env.overdue_phase(config.MAX_RED_S)
        return policy(env, state) if overdue is None else overdue
    return act


class LegacyPolicy:
    """Agent z pierwszej wersji projektu (liniowa nagroda, widoczne tylko pasy wlotowe), do porównań."""

    def __init__(self, path: Path = config.LEGACY_MODEL_PATH) -> None:
        ckpt = torch.load(path, map_location="cpu")
        self.net = QNetwork(ckpt["state_dim"], ckpt["n_actions"], ckpt["hidden_dims"])
        self.net.load_state_dict(ckpt["q_net"])

    def __call__(self, env: TrafficLightEnv, state: np.ndarray) -> int:
        lane = env.sumo.lane
        rows = np.array([[lane.getLastStepHaltingNumber(l) / cap, lane.getWaitingTime(l) / 300.0,
                          lane.getLastStepMeanSpeed(l) / max(1.0, lane.getMaxSpeed(l))]
                         for l, cap in zip(env.lane_ids, env.lane_caps)])
        obs = np.concatenate([rows.T.ravel(), np.eye(env.n_phases)[env.current_phase], [env.green_time / 60.0]])
        with torch.no_grad():
            q = self.net(torch.as_tensor(np.clip(obs, 0.0, 1.0), dtype=torch.float32).unsqueeze(0))
        return int(q.argmax().item())


def make_policy(name: str, seed: int = 0, model: Path = config.BEST_MODEL_PATH) -> tuple[Policy, config.Params]:
    """Tworzy politykę o podanej nazwie oraz parametry środowiska, których wymaga."""
    if name == "random":
        rng = np.random.default_rng(seed)
        return lambda env, state: int(rng.integers(env.n_phases)), config.Params()
    if name == "rl":
        agent = DQNAgent.load(model)
        return with_red_limit(lambda env, state: agent.act(state, greedy=True)), agent.params
    return {"baseline": baseline_policy, "heuristic": with_red_limit(heuristic_policy),
            "rl_v1": LegacyPolicy() if name == "rl_v1" else None}[name], config.Params()


# ---------------------------------------------------------------------- pojedynczy przebieg
def network_loss(tripinfo: Path) -> float:
    """Średnia strata czasu na auto w całej sieci (z opóźnieniem wjazdu i autami, które nie dojechały)."""
    losses = []
    for _, el in ET.iterparse(tripinfo, events=("end",)):
        if el.tag == "tripinfo" and float(el.get("depart", 0.0)) >= 0:
            losses.append(float(el.get("timeLoss", 0.0)) + max(0.0, float(el.get("departDelay", 0.0))))
            el.clear()
    return float(np.mean(losses)) if losses else 0.0


def run_episode(policy: Policy, params: config.Params, seed: int, period: float, use_gui: bool = False,
                gui_args: list[str] | None = None) -> tuple[dict[str, float], pd.DataFrame]:
    """Przeprowadza jeden epizod i zwraca ``(metryki, przebieg w czasie)``."""
    with tempfile.TemporaryDirectory() as tmp:
        tripinfo = Path(tmp) / "tripinfo.xml"
        env = TrafficLightEnv(params, use_gui=use_gui, agent_control=policy is not baseline_policy,
                              route_file=scenario(seed, period), tripinfo_path=tripinfo, sumo_seed=seed,
                              gui_args=gui_args)
        rows, done = [], False
        try:
            state, info = env.reset()
            if use_gui:
                _focus_gui(env)
            while not done:
                state, _, terminated, truncated, info = env.step(policy(env, state))
                done = terminated or truncated
                rows.append(info)
            metrics = env.episode_metrics()
        finally:
            env.close()
        metrics["switches"] = float(sum(r["switched"] for r in rows))
        metrics["net_loss"] = network_loss(tripinfo)
    return metrics, pd.DataFrame(rows)


def score(metrics: dict[str, float], reference: dict[str, float]) -> float:
    """Ocena J: średni stosunek czterech metryk do programu stałoczasowego SUMO (1 = tak samo, mniej = lepiej).

    Nie zależy od wag nagrody, więc tylko nią wolno porównywać agentów uczonych z różnymi wagami.
    """
    return float(np.mean([metrics[k] / max(reference[k], 1e-6) for k in SCORE_METRICS]))


# ---------------------------------------------------------------------- pełne porównanie
def _job(model: Path, job: tuple[str, int, float]) -> tuple[dict[str, Any], pd.DataFrame]:
    name, seed, period = job
    torch.set_num_threads(1)
    policy, params = make_policy(name, seed, model)
    metrics, series = run_episode(policy, params, seed, period)
    return {"policy": name, "seed": seed, "period": period, **metrics}, series.assign(policy=name, seed=seed,
                                                                                      period=period)


def compare(names: list[str], seeds: tuple[int, ...], periods: tuple[float, ...], model: Path,
            workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Uruchamia wszystkie polityki na wszystkich scenariuszach (równolegle)."""
    jobs = [(n, s, p) for p in periods for s in seeds for n in names]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(scenario, *zip(*[(s, p) for p in periods for s in seeds])))
        results = list(pool.map(partial(_job, model), jobs))
    table = pd.DataFrame([r for r, _ in results])
    ref = {(r["seed"], r["period"]): r for r, _ in results if r["policy"] == "baseline"}
    table["J"] = [score(r, ref[r["seed"], r["period"]]) for r, _ in results]
    return table, pd.concat([s for _, s in results], ignore_index=True)


def print_tables(table: pd.DataFrame) -> None:
    """Wypisuje średnie metryki każdej polityki dla każdego poziomu ruchu."""
    cols = {"mean_wait": "śr. czek.", "p95_wait": "95% czek.", "max_wait": "najdł.", "max_red": "bez ziel.",
            "mean_queue": "kolejka",
            "net_loss": "strata sieć", "arrived": "dojechało", "teleports": "telep.", "switches": "zmiany", "J": "J"}
    for period in table["period"].unique():
        part = table[table["period"] == period]
        agg = part.groupby("policy", sort=False)[list(cols)].mean().rename(columns=cols).round(2)
        agg.index = [LABELS[i] for i in agg.index]
        print(f"\n=== Ruch: nowe auto co {period} s (średnia z {part['seed'].nunique()} scenariuszy) ===")
        print(agg.to_string(na_rep="-"))
    print("\nJ: średni stosunek metryk do programu SUMO (1 = tak samo, mniej = lepiej).")


def plot_comparison(table: pd.DataFrame, series: pd.DataFrame, out: Path = config.EVAL_PLOT_PATH) -> None:
    """Rysuje metryki polityk (słupki = średnia, kropki = scenariusze) i przebieg najdłuższego czekania."""
    period = config.TEST_PERIODS[0] if config.TEST_PERIODS[0] in set(table["period"]) else table["period"].iloc[0]
    part, names = table[table["period"] == period], list(table["policy"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    panels = [*SCORE_METRICS.items(), ("mean_queue", "Średnia kolejka przed skrzyżowaniem [aut]")]
    for ax, (key, title) in zip(axes.ravel(), panels):
        for i, n in enumerate(names):
            vals = part.loc[part["policy"] == n, key]
            ax.bar(i, vals.mean(), color=COLORS[n], width=0.7)
            ax.scatter([i] * len(vals), vals, color="black", s=12, alpha=0.5, zorder=3)
            ax.annotate(f"{vals.mean():.1f}", (i, vals.max()), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontweight="bold")
        ax.set_xticks(range(len(names)), [LABELS[n] for n in names], rotation=15)
        ax.set_title(title)
        ax.margins(y=0.15)
    ax = axes[1, 2]
    seed = part["seed"].iloc[0]
    for n in names:
        s = series[(series["policy"] == n) & (series["seed"] == seed) & (series["period"] == period)]
        ax.plot(s["sim_time"] / 60, s["longest_wait"], color=COLORS[n], label=LABELS[n], lw=1.2)
    ax.set_title(f"Najdłużej czekające auto w danej chwili [s], ziarno {seed}")
    ax.set_xlabel("Czas symulacji [min]")
    ax.legend(fontsize=8)
    for ax in axes.ravel():
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Główne skrzyżowanie, nowe auto co {period} s, {part['seed'].nunique()} scenariuszy testowych")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------- GUI
def _focus_gui(env: TrafficLightEnv) -> None:
    """Ustawia widok sumo-gui na głównym skrzyżowaniu."""
    xs, ys = zip(*[env.sumo.lane.getShape(l)[-1] for l in env.lane_ids])
    view = env.sumo.gui.getIDList()[0]
    env.sumo.gui.setBoundary(view, min(xs) - 60, min(ys) - 60, max(xs) + 60, max(ys) + 60)


def main() -> None:
    """Punkt wejścia CLI."""
    config.setup_console()
    parser = argparse.ArgumentParser(description="Ewaluacja polityk sterowania sygnalizacją")
    parser.add_argument("--model", type=Path, default=config.BEST_MODEL_PATH)
    parser.add_argument("--gui", action="store_true", help="pokaż jedną politykę (--policy) w sumo-gui")
    parser.add_argument("--policy", choices=list(LABELS), default="rl", help="polityka w trybie --gui")
    parser.add_argument("--compare-gui", nargs="*", metavar="POLITYKA", choices=list(LABELS), default=None,
                        help="dwa okna sumo-gui obok siebie na tym samym ruchu (domyślnie: random rl)")
    parser.add_argument("--period", type=float, default=config.TEST_PERIOD, help="natężenie ruchu w GUI")
    parser.add_argument("--delay", type=int, default=50, help="opóźnienie kroku w GUI [ms]")
    parser.add_argument("--window", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--length", type=int, default=None, help="skrócony czas epizodu [s] (do testów)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.length:
        config.EPISODE_LENGTH_S = args.length
    config.ensure_dirs()

    if args.compare_gui is not None:
        names = args.compare_gui or ["random", "rl"]
        scenario(config.TEST_SEED, args.period)
        print(f"[evaluate] Dwa okna na tym samym ruchu: {' (lewe), '.join(LABELS[n] for n in names)} (prawe)")
        common = [sys.executable, str(Path(__file__).resolve()), "--gui", "--model", str(args.model), "--period",
                  str(args.period), "--delay", str(args.delay)] + (["--length", str(args.length)] if args.length else [])
        procs = [subprocess.Popen([*common, "--policy", n, "--window", str(i)]) for i, n in enumerate(names)]
        for p in procs:
            p.wait()
        return

    if args.gui:
        policy, params = make_policy(args.policy, config.TEST_SEED, args.model)
        gui_args = ["--delay", str(args.delay)]
        if args.window is not None:
            gui_args += ["--window-size", "950,950", "--window-pos", f"{int(args.window) * 955},20"]
        print(f"[evaluate] {LABELS[args.policy]} w sumo-gui...")
        metrics, _ = run_episode(policy, params, config.TEST_SEED, args.period, use_gui=True, gui_args=gui_args)
        print(f"[evaluate] {LABELS[args.policy]}: średnie czekanie {metrics['mean_wait']:.1f} s, "
              f"najdłuższe {metrics['max_wait']:.0f} s")
        return

    names = [n for n in LABELS if (n != "rl_v1" or config.LEGACY_MODEL_PATH.exists())
             and (n != "rl" or args.model.exists())]
    print(f"[evaluate] Polityki: {', '.join(LABELS[n] for n in names)}; {len(config.TEST_SEEDS)} scenariuszy "
          f"na każdy z {len(config.TEST_PERIODS)} poziomów ruchu...")
    table, series = compare(names, config.TEST_SEEDS, config.TEST_PERIODS, args.model, args.workers)
    table.to_csv(config.EVAL_TABLE_PATH, index=False)
    print_tables(table)
    plot_comparison(table, series)
    print(f"[evaluate] Zapisano: {config.EVAL_TABLE_PATH.name}, {config.EVAL_PLOT_PATH.name}")


if __name__ == "__main__":
    main()
