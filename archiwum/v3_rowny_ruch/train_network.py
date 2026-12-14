"""Trening zespołu agentów: każdy steruje jednym skrzyżowaniem, wszyscy uczą się w tej samej symulacji."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from dataclasses import dataclass, field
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
from evaluate import SCORE_METRICS, score  # noqa: E402
from evaluate_network import COLORS, LABELS, run_network_episode, run_policy, team_policy  # noqa: E402
from network_env import NetworkEnv  # noqa: E402
from progress import run_parallel, tick  # noqa: E402
from traffic_generator import scenario, train_scenario  # noqa: E402


@dataclass(frozen=True)
class Setup:
    """Ustawienia jednego treningu zespołu."""

    cooperative: bool = True          # czy agenci widzą sąsiadów i nadjeżdżające auta
    share: float = 0.0                # waga kosztu sąsiadów w nagrodzie (w pilotażu każda wartość > 0 szkodziła)
    guided: float = 0.0               # jaka część akcji próbnych pochodzi z heurystyki zamiast z losowania
    params: config.Params = field(default_factory=lambda: config.Params(
        wait_threshold_s=10.0, wait_exponent=2.0, switch_penalty=0.1, lr=5e-4, gamma=0.95, hidden_dims=(128, 128)))


def train_team(name: str, setup: Setup, seed: int, episodes: int, reference: list[dict[str, float]],
               costs: list[float]) -> dict[str, Any]:
    """Trenuje jeden zespół i zapisuje najlepszy model oraz log w ``results/strojenie_sieci/<name>``.

    ``reference`` to metryki programu SUMO na scenariuszach walidacyjnych (mianownik oceny J), a ``costs`` to średni
    koszt każdego skrzyżowania przy sterowaniu heurystyką (skala nagród).
    """
    config.setup_console()
    torch.set_num_threads(1)
    folder = config.NET_TUNING_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    summary_path = folder / f"wynik_{episodes}.json"
    if summary_path.exists():
        tick(episodes)
        return json.loads(summary_path.read_text(encoding="utf-8"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    share = setup.share
    env = NetworkEnv(setup.params, cooperative=setup.cooperative)
    # Przy dobrym sterowaniu każdy agent ma dzięki temu podobny koszt (poniżej 1 na 5 s), mimo różnego ruchu.
    # Skalą nie może być program SUMO: na dwóch skrzyżowaniach jest tak zły, że nagrody byłyby tam bliskie zera.
    scales = [1.0 / (config.NET_COST_FLOOR + 2 * (costs[k] + share * sum(costs[n] for n in j.neighbours)))
              for k, j in enumerate(env.junctions)]
    env.route_file = scenario(*config.NET_VALIDATION_SCENARIOS[0])
    env.reset()
    dims = [(len(env.observe(k)), j.n_phases) for k, j in enumerate(env.junctions)]
    env.close()
    team = NetworkAgents(dims, scales, setup.params, setup.cooperative, share)

    log: list[dict[str, float]] = []
    best = float("inf")
    for episode in range(1, episodes + 1):
        traffic_seed, period = train_scenario(episode, config.NET_TRAIN_PERIOD_RANGE)
        row = {"episode": episode, "period": period,
               **_run_episode(env, team, setup, scenario(traffic_seed, period), traffic_seed + 10_000 * seed)}
        if (episode % config.VALIDATE_EVERY == 0 and episode >= config.VALIDATE_FROM) or episode == episodes:
            val = validate(team, reference)
            row.update({f"val_{k}": v for k, v in val.items()})
            if val["J"] < best:
                best = val["J"]
                team.save(folder / "model.pt")
        log.append(row)
        pd.DataFrame(log).to_csv(folder / "log.csv", index=False)
        tick()
    scores = sorted((r["val_J"], r["val_mean_wait"], r["val_max_wait"]) for r in log if "val_J" in r)
    summary = {"name": name, "seed": seed, "episodes": episodes, "rank": float(np.mean([s[0] for s in scores[:3]])),
               "best_J": best, "mean_wait": scores[0][1], "max_wait": scores[0][2],
               "cooperative": setup.cooperative, "share": share, "guided": setup.guided,
               **{k: v for k, v in setup.params.to_dict().items() if k != "reward_scale"}}
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _run_episode(env: NetworkEnv, team: NetworkAgents, setup: Setup, route: Path, sumo_seed: int) -> dict[str, float]:
    """Jeden epizod treningowy: zbiera doświadczenia wszystkich agentów i uczy każdego po jego decyzji."""
    env.route_file, env.sumo_seed = route, sumo_seed
    env.reset()
    n = len(env.junctions)
    # Ostatnia decyzja każdego agenta: (stan, akcja, czas, koszt własny i sąsiadów, liczba zmian fazy).
    last: list[tuple[np.ndarray, int, int, float, bool] | None] = [None] * n
    losses: list[float] = []

    def cost(k: int) -> float:
        j = env.junctions[k]
        return j.total_cost + team.share * sum(env.junctions[m].total_cost for m in j.neighbours)

    try:
        done = False
        while not done:
            ready, done = env.advance()
            for k in ready:
                agent, j = team.agents[k], env.junctions[k]
                state, now = env.observe(k), cost(k)
                if last[k] is not None:
                    old_state, action, t0, cost0, switched = last[k]
                    reward = (-agent.params.reward_scale * (now - cost0) / config.DELTA_TIME_S
                              - agent.params.switch_penalty * float(switched))
                    agent.remember(old_state, action, reward, state, False, env.time - t0)
                    loss = agent.learn()
                    if loss is not None:
                        losses.append(loss)
                if done:
                    continue
                overdue = j.overdue_phase()
                if overdue is not None:
                    action = overdue
                elif setup.guided and random.random() < agent.epsilon * setup.guided:
                    action = env.heuristic_action(k)
                else:
                    action = agent.act(state)
                last[k] = (state, action, env.time, now, action != j.phase)
                env.act(k, action)
        return {"cost": sum(j.total_cost for j in env.junctions) / env.time, "teleports": float(env.teleports),
                "switches": float(sum(j.switches for j in env.junctions)), "epsilon": team.agents[0].epsilon,
                "loss": float(np.mean(losses)) if losses else float("nan")}
    finally:
        env.close()


def validate(team: NetworkAgents, reference: list[dict[str, float]]) -> dict[str, float]:
    """Sprawdza zespół bez losowych akcji na scenariuszach walidacyjnych (średnie metryki i ocena J)."""
    results = [run_network_episode(team_policy(team), team.params, s, p, team.cooperative)
               for s, p in config.NET_VALIDATION_SCENARIOS]
    out = {k: float(np.mean([m[k] for m in results])) for k in SCORE_METRICS}
    out["J"] = float(np.mean([score(m, ref) for m, ref in zip(results, reference)]))
    return out


def _heuristic_cost(params: config.Params, seed: int, period: float) -> dict[str, float]:
    return run_network_episode(lambda env, k: env.heuristic_action(k), params, seed, period)


def prepare(setups: list[Setup], episodes: int,
            workers: int) -> tuple[list[dict[str, float]], list[list[float]], float]:
    """Generuje ruch i mierzy punkty odniesienia.

    Zwraca metryki programu SUMO, koszty skrzyżowań przy heurystyce (dla każdego ustawienia) i ocenę J heurystyki.
    """
    traffic = [train_scenario(e, config.NET_TRAIN_PERIOD_RANGE) for e in range(1, episodes + 1)]
    run_parallel(scenario, traffic + list(config.NET_VALIDATION_SCENARIOS), workers, "przygotowanie ruchu")
    scenarios = list(config.NET_VALIDATION_SCENARIOS)
    reference = run_parallel(run_policy, [("baseline", *sc) for sc in scenarios], workers, "program SUMO")
    heuristic = run_parallel(run_policy, [("heuristic", *sc) for sc in scenarios], workers, "heurystyka")
    costs: dict[tuple[float, float], list[float]] = {}
    for s in setups:
        key = (s.params.wait_threshold_s, s.params.wait_exponent)
        if key not in costs:
            runs = run_parallel(_heuristic_cost, [(s.params, *sc) for sc in scenarios], workers, "skala nagród")
            costs[key] = [float(np.mean([m[name] for m in runs])) for name in runs[0] if name.startswith("cost_")]
    return (reference, [costs[s.params.wait_threshold_s, s.params.wait_exponent] for s in setups],
            float(np.mean([score(m, r) for m, r in zip(heuristic, reference)])))


def run_setups(setups: dict[str, Setup], seeds: list[int], episodes: int, workers: int, title: str) -> pd.DataFrame:
    """Trenuje podane ustawienia na podanych ziarnach i zwraca tabelę wyników od najlepszego."""
    reference, costs, heuristic = prepare(list(setups.values()), episodes, workers)
    jobs = [(f"{n}_s{seed}", s, seed, episodes, reference, c) for (n, s), c in zip(setups.items(), costs)
            for seed in seeds]
    results = run_parallel(train_team, jobs, workers, title, units_per_job=episodes)
    table = pd.DataFrame(results).sort_values("rank")
    print(f"\n[trening] Ocena J na walidacji (mniej = lepiej). Heurystyka dla porównania: {heuristic:.3f}")
    print(table[["name", "rank", "best_J", "mean_wait", "max_wait"]].round(3).to_string(index=False), flush=True)
    return table


def plot_training(folders: dict[str, Path], out: Path = config.RESULTS_DIR / "siec_uczenie.png") -> None:
    """Rysuje ocenę walidacyjną i koszt w kolejnych epizodach dla wybranych zespołów."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for kind, folder in folders.items():
        log = pd.read_csv(folder / "log.csv")
        val = log.dropna(subset=["val_J"])
        axes[0].plot(val["episode"], val["val_J"], marker="o", ms=4, color=COLORS[kind], label=LABELS[kind])
        axes[1].plot(log["episode"], log["cost"].rolling(10, min_periods=1).mean(), color=COLORS[kind],
                     label=LABELS[kind])
    axes[0].set_title("Ocena J na walidacji (1 = program SUMO, mniej = lepiej)")
    axes[1].set_title("Koszt całej sieci w treningu (średnia z 10 epizodów)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Epizod")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    """Punkt wejścia CLI: trenuje agentów niezależnych i współpracujących na kilku ziarnach, zapisuje najlepszych."""
    config.setup_console()
    parser = argparse.ArgumentParser(description="Trening zespołu agentów sterujących wszystkimi światłami")
    parser.add_argument("--episodes", type=int, default=config.DEFAULT_EPISODES)
    parser.add_argument("--seeds", type=int, default=4, help="liczba niezależnych treningów każdej wersji")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    config.ensure_dirs()
    setups = {"independent": Setup(cooperative=False), "cooperative": Setup(cooperative=True)}
    table = run_setups(setups, list(range(1, args.seeds + 1)), args.episodes, args.workers, "trening agentów")
    folders = {}
    for kind in setups:
        best = table[table["name"].str.startswith(kind)].sort_values("best_J").iloc[0]
        folders[kind] = config.NET_TUNING_DIR / str(best["name"])
        shutil.copy(folders[kind] / "model.pt", config.NET_MODEL_PATHS[kind])
    table.to_csv(config.NET_TUNING_DIR / "wyniki.csv", index=False)
    plot_training(folders)
    print("[trening] Gotowe. Porównanie wszystkich metod: python evaluate_network.py")


if __name__ == "__main__":
    main()
