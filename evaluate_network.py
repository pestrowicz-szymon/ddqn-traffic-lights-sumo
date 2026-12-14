"""Porównanie sterowania całą siecią: program SUMO, jeden agent, heurystyka i zespoły agentów RL.

Wszystkie metryki dotyczą całej podróży każdego auta przez sieć, a nie tylko głównego skrzyżowania.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402
from agent import NetworkAgents  # noqa: E402
from environment import TrafficLightEnv  # noqa: E402
from evaluate import make_policy, score  # noqa: E402
from network_env import NetworkEnv  # noqa: E402
from progress import run_parallel  # noqa: E402
from traffic_generator import scenario, tuned_program  # noqa: E402

NetworkPolicy = Callable[[NetworkEnv, int], int]  # (środowisko, numer skrzyżowania) -> faza

LABELS: dict[str, str] = {"random": "Losowe", "baseline": "Program SUMO",
                          "tuned": "Program dostrojony", "single": "Jeden agent RL",
                          "heuristic": "Heurystyka", "independent": "Agenci niezależni",
                          "cooperative": "Agenci widzący sąsiadów"}
COLORS: dict[str, str] = {"random": "#9a9a9a", "baseline": "#4c78a8", "tuned": "#8fb8de",
                          "single": "#b279a2", "heuristic": "#e0a030",
                          "independent": "#7cc49a", "cooperative": "#1f7a48"}
# Parametry kosztu używane przez heurystykę (wybrane na ziarnach 7101-7112).
HEURISTIC_PARAMS = config.Params(wait_threshold_s=40.0, wait_exponent=2.0)


# ---------------------------------------------------------------------- pojedynczy przebieg
def trip_metrics(tripinfo: Path) -> dict[str, float]:
    """Metryki z pliku podróży: czekanie i strata czasu każdego auta, także tych, które nie zdążyły wjechać."""
    waits, losses, stops = [], [], []
    for _, el in ET.iterparse(tripinfo, events=("end",)):
        if el.tag == "tripinfo":
            delay = max(0.0, float(el.get("departDelay", 0.0)))
            waits.append(float(el.get("waitingTime", 0.0)) + delay)
            losses.append(float(el.get("timeLoss", 0.0)) + delay)
            stops.append(float(el.get("waitingCount", 0.0)))
            el.clear()
    w = np.array(waits or [0.0])
    return {"mean_wait": float(w.mean()), "p95_wait": float(np.percentile(w, 95)), "max_wait": float(w.max()),
            "net_loss": float(np.mean(losses or [0.0])), "stops": float(np.mean(stops or [0.0]))}


def run_network_episode(policy: NetworkPolicy | None, params: config.Params, seed: int, period: float,
                        cooperative: bool = False, use_gui: bool = False, gui_args: list[str] | None = None,
                        red_limit: bool = True, program_file: Path | None = None) -> dict[str, float]:
    """Przeprowadza jeden epizod i zwraca metryki sieci. ``policy=None`` oznacza program stałoczasowy SUMO.

    ``red_limit`` włącza regułę bezpieczeństwa: relacja czekająca bez zielonego ponad ``MAX_RED_S`` ma pierwszeństwo.
    ``program_file`` podmienia programy stałoczasowe zapisane w sieci.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tripinfo = Path(tmp) / "tripinfo.xml"
        env = NetworkEnv(params, scenario(seed, period), seed, tripinfo, cooperative=cooperative,
                         fixed_program=policy is None, program_file=program_file, use_gui=use_gui, gui_args=gui_args)
        try:
            env.reset()
            if use_gui:
                env.sumo.gui.setSchema(env.sumo.gui.getIDList()[0], "real world")
            while True:
                ready, done = env.advance()
                if done:
                    break
                for k in ready if policy is not None else []:
                    overdue = env.junctions[k].overdue_phase() if red_limit else None
                    env.act(k, policy(env, k) if overdue is None else overdue)
            metrics = {"teleports": float(env.teleports),
                       "max_red": float("nan") if policy is None else float(max(j.max_red for j in env.junctions)),
                       **{f"cost_{k}": j.total_cost / env.time for k, j in enumerate(env.junctions)}}
        finally:
            env.close()
        return {**trip_metrics(tripinfo), **metrics}


def team_policy(team: NetworkAgents) -> NetworkPolicy:
    """Polityka zespołu: każdym skrzyżowaniem steruje jego własny agent."""
    return lambda env, k: team.agents[k].act(env.observe(k), greedy=True)


def run_policy(name: str, seed: int, period: float, use_gui: bool = False,
               gui_args: list[str] | None = None, model: Path | None = None) -> dict[str, float]:
    """Uruchamia politykę o podanej nazwie (klucz ``LABELS``). ``model`` to inny plik zespołu niż domyślny."""
    torch.set_num_threads(1)
    if name == "single":
        return _run_single(seed, period, use_gui, gui_args)
    if name in config.NET_MODEL_PATHS:
        team = NetworkAgents.load(model or config.NET_MODEL_PATHS[name])
        return run_network_episode(team_policy(team), team.params, seed, period, team.cooperative, use_gui, gui_args)
    rng = np.random.default_rng(seed)
    policy: dict[str, NetworkPolicy | None] = {
        "baseline": None, "tuned": None, "heuristic": lambda env, k: env.heuristic_action(k),
        "random": lambda env, k: int(rng.integers(env.junctions[k].n_phases))}
    return run_network_episode(policy[name], HEURISTIC_PARAMS, seed, period, False, use_gui, gui_args,
                               red_limit=name != "random",
                               program_file=tuned_program(period) if name == "tuned" else None)


def _run_single(seed: int, period: float, use_gui: bool, gui_args: list[str] | None) -> dict[str, float]:
    """Poprzednia wersja projektu: agent tylko na głównym skrzyżowaniu, reszta na programach SUMO."""
    policy, params = make_policy("rl")
    with tempfile.TemporaryDirectory() as tmp:
        tripinfo = Path(tmp) / "tripinfo.xml"
        env = TrafficLightEnv(params, use_gui=use_gui, route_file=scenario(seed, period), tripinfo_path=tripinfo,
                              sumo_seed=seed, gui_args=gui_args)
        try:
            state, _ = env.reset()
            done = False
            while not done:
                state, _, _, done, _ = env.step(policy(env, state))
            teleports = env.episode_metrics()["teleports"]
        finally:
            env.close()
        return {**trip_metrics(tripinfo), "teleports": teleports}


# ---------------------------------------------------------------------- porównanie
def _job(name: str, seed: int, period: float) -> dict[str, Any]:
    return {"policy": name, "seed": seed, "period": period, **run_policy(name, seed, period)}


def add_scores(table: pd.DataFrame) -> pd.DataFrame:
    """Dodaje ocenę J liczoną względem programu SUMO na tym samym ruchu."""
    ref = {(r["seed"], r["period"]): r for r in table[table["policy"] == "baseline"].to_dict("records")}
    return table.assign(J=[score(r, ref[r["seed"], r["period"]]) for r in table.to_dict("records")])


def print_tables(table: pd.DataFrame) -> None:
    """Wypisuje średnie metryki dla każdego poziomu ruchu."""
    cols = {"mean_wait": "śr. czek.", "p95_wait": "95% czek.", "max_wait": "najdł.", "net_loss": "strata czasu", "stops": "zatrzymania",
            "teleports": "telep.", "max_red": "bez ziel.", "J": "J"}
    for period in table["period"].unique():
        part = table[table["period"] == period]
        agg = part.groupby("policy", sort=False)[list(cols)].mean().rename(columns=cols).round(2)
        agg.index = [LABELS[i] for i in agg.index]
        print(f"\n=== Cała sieć, nowe auto co {period} s (średnia z {part['seed'].nunique()} scenariuszy) ===")
        print(agg.to_string(na_rep="-"))
    print("\nJ: średni stosunek czterech metryk do programu SUMO (1 = tak samo, mniej = lepiej).")


def plot_comparison(table: pd.DataFrame, out: Path = config.NET_EVAL_PLOT_PATH) -> None:
    """Rysuje średnie i najdłuższe czekanie dla każdego poziomu ruchu (kropka = jeden scenariusz)."""
    names = list(table["policy"].unique())
    periods = sorted(table["period"].unique(), reverse=True)
    rows = [("mean_wait", "Średnie czekanie w całej podróży [s]"), ("max_wait", "Najdłuższe czekanie [s]")]
    fig, axes = plt.subplots(2, len(periods), figsize=(5.2 * len(periods), 9), squeeze=False)
    for row, (key, title) in zip(axes, rows):
        for ax, period in zip(row, periods):
            part = table[table["period"] == period]
            for i, n in enumerate(names):
                vals = part.loc[part["policy"] == n, key]
                ax.bar(i, vals.mean(), color=COLORS[n], width=0.7)
                ax.scatter([i] * len(vals), vals, color="black", s=10, alpha=0.45, zorder=3)
                ax.annotate(f"{vals.mean():.0f}", (i, vals.max()), xytext=(0, 5), textcoords="offset points",
                            ha="center", fontweight="bold")
            ax.set_xticks(range(len(names)), [LABELS[n] for n in names], rotation=25, ha="right")
            ax.set_title(f"{title}\nnowe auto co {period} s", fontsize=11)
            ax.grid(axis="y", alpha=0.3)
            ax.margins(y=0.12)
            ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    """Punkt wejścia CLI."""
    config.setup_console()
    parser = argparse.ArgumentParser(description="Porównanie sterowania całą siecią świateł")
    parser.add_argument("--gui", action="store_true", help="pokaż jedną politykę (--policy) w sumo-gui")
    parser.add_argument("--policy", choices=list(LABELS), default="independent")
    parser.add_argument("--model", type=Path, default=None,
                        help="inny plik zespołu dla independent/cooperative w trybie GUI, np. z archiwum")
    parser.add_argument("--compare-gui", nargs="*", metavar="POLITYKA", choices=list(LABELS), default=None,
                        help="dwa okna obok siebie na tym samym ruchu (domyślnie: baseline independent)")
    parser.add_argument("--period", type=float, default=config.NET_TEST_PERIODS[0], help="natężenie ruchu w GUI (co ile sekund nowe auto)")
    parser.add_argument("--delay", type=int, default=50, help="opóźnienie kroku w GUI [ms]")
    parser.add_argument("--window", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--length", type=int, default=None, help="skrócony czas epizodu [s] (do testów)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.length:
        config.EPISODE_LENGTH_S = args.length
    config.ensure_dirs()
    names = (args.compare_gui or ["baseline", "independent"]) if args.compare_gui is not None else [args.policy]
    if args.model and ((not args.gui and args.compare_gui is None) or sum(n in config.NET_MODEL_PATHS for n in names) != 1):
        parser.error("--model działa z --gui lub --compare-gui i dokładnie jedną polityką independent/cooperative")

    if args.compare_gui is not None:
        scenario(config.TEST_SEED, args.period)
        print(f"[siec] Dwa okna na tym samym ruchu: {' (lewe), '.join(LABELS[n] for n in names)} (prawe)")
        common = [sys.executable, str(Path(__file__).resolve()), "--gui", "--period", str(args.period),
                  "--delay", str(args.delay)] + (["--length", str(args.length)] if args.length else [])
        model = ["--model", str(args.model)] if args.model else []
        procs = [subprocess.Popen([*common, "--policy", n, "--window", str(i),
                                   *(model if n in config.NET_MODEL_PATHS else [])]) for i, n in enumerate(names)]
        for p in procs:
            p.wait()
        return

    if args.gui:
        gui_args = ["--delay", str(args.delay)]
        if args.window is not None:
            gui_args += ["--window-size", "950,950", "--window-pos", f"{args.window * 955},20"]
        m = run_policy(args.policy, config.TEST_SEED, args.period, use_gui=True, gui_args=gui_args,
                       model=args.model)
        print(f"[siec] {LABELS[args.policy]}: średnie czekanie {m['mean_wait']:.1f} s, najdłuższe {m['max_wait']:.0f} s")
        return

    names = [n for n in LABELS if n not in config.NET_MODEL_PATHS or config.NET_MODEL_PATHS[n].exists()]
    jobs = [(n, s, p) for p in config.NET_TEST_PERIODS for s in config.NET_TEST_SEEDS for n in names]
    run_parallel(scenario, sorted({(s, p) for _, s, p in jobs}), args.workers, "przygotowanie ruchu")
    run_parallel(tuned_program, [(p,) for p in config.NET_TEST_PERIODS], args.workers, "dostrajanie programu SUMO")
    table = add_scores(pd.DataFrame(run_parallel(_job, jobs, args.workers, "test całej sieci")))
    table.to_csv(config.NET_EVAL_TABLE_PATH, index=False)
    print_tables(table)
    plot_comparison(table)
    print(f"[siec] Zapisano: {config.NET_EVAL_TABLE_PATH.name}, {config.NET_EVAL_PLOT_PATH.name}")


if __name__ == "__main__":
    main()
