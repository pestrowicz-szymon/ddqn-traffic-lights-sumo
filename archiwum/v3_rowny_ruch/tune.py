"""Automatyczne szukanie wag nagrody i hiperparametrów: wiele agentów, kolejne rundy, słabsze odpadają.

Runda 1: dużo konfiguracji, krótki trening. Runda 2: najlepsze uczą się dalej od miejsca, w którym skończyły.
Runda 3: finaliści trenują od zera na kilku ziarnach, żeby odróżnić dobrą konfigurację od szczęśliwego trafu.

Konfiguracje porównywane są oceną J (``evaluate.score``), a nie nagrodą: nagroda zależy od wag, więc wystarczyłoby
je zmniejszyć, żeby "wygrać". Przerwane szukanie wznawia się tym samym poleceniem.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402
from traffic_generator import scenario, train_scenario  # noqa: E402
from train import TrainingRun, plot_training_curve, start_run, train  # noqa: E402

SEARCH_SPACE: dict[str, list[Any]] = {
    "wait_threshold_s": [10.0, 20.0, 40.0],
    "wait_exponent": [1.0, 1.5, 2.0, 3.0],      # 1.0 = kara liniowa, jako punkt odniesienia
    "switch_penalty": [0.0, 0.05, 0.1, 0.3],
    "lr": [2e-4, 5e-4, 1e-3],
    "gamma": [0.9, 0.95, 0.98],
    "hidden_dims": [(64, 64), (128, 128), (256, 256)],
}
PARAM_LABELS: dict[str, str] = {"wait_threshold_s": "Próg czekania [s]", "wait_exponent": "Wykładnik kary",
                                "switch_penalty": "Kara za zmianę fazy", "lr": "Krok uczenia (LR)",
                                "gamma": "Dyskonto (gamma)", "hidden_dims": "Rozmiar sieci"}


def sample_configs(n: int, seed: int = 0) -> list[config.Params]:
    """Losuje ``n`` różnych konfiguracji; pierwsza to zawsze wartości domyślne z ``config.Params``."""
    rng = random.Random(seed)
    configs = [config.Params()]
    while len(configs) < n:
        candidate = config.Params(**{k: rng.choice(v) for k, v in SEARCH_SPACE.items()})
        if candidate not in configs:
            configs.append(candidate)
    return configs


def ranking_score(log: list[dict[str, float]]) -> float:
    """Średnia z 3 najlepszych walidacji: jeden szczęśliwy wynik nie wystarczy, żeby przejść dalej."""
    scores = sorted(r["val_J"] for r in log if "val_J" in r)
    return float(np.mean(scores[:3]))


def run_trial(name: str, params: config.Params, seed: int, episodes: int) -> dict[str, Any]:
    """Trenuje jednego agenta do ``episodes`` epizodów (kontynuując, jeśli ma już zapisany stan)."""
    config.setup_console()
    torch.set_num_threads(1)
    folder = config.TUNING_DIR / name
    folder.mkdir(parents=True, exist_ok=True)
    summary_path, state_path = folder / f"wynik_{episodes}.json", folder / "stan.pt"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    # weights_only=False: plik zawiera cały stan treningu i pochodzi wyłącznie z tego skryptu.
    run: TrainingRun = (torch.load(state_path, weights_only=False) if state_path.exists()
                        else start_run(params, seed))
    train(run, episodes, folder / "model.pt", folder / "log.csv", name, verbose=False)
    tmp = state_path.with_suffix(".tmp")
    torch.save(run, tmp)
    tmp.replace(state_path)
    summary = {"name": name, "seed": seed, "episodes": episodes, "rank": ranking_score(run.log),
               "best_J": run.best_score, **run.best_metrics, "params": run.params.to_dict()}
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_round(number: int, trials: list[tuple[str, config.Params, int]], episodes: int,
              workers: int) -> list[dict[str, Any]]:
    """Uruchamia rundę równolegle i zwraca wyniki od najlepszego."""
    print(f"\n[tune] Runda {number}: {len(trials)} treningów do {episodes} epizodów, {workers} naraz", flush=True)
    t0, results = time.time(), []
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as pool:
        futures = {pool.submit(run_trial, n, p, s, episodes): n for n, p, s in trials}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:  # noqa: BLE001 - jeden nieudany trening nie może przerwać całej nocy
                print(f"[tune] BŁĄD w treningu {futures[future]}: {exc!r}", flush=True)
                continue
            r = results[-1]
            print(f"[tune] {len(results)}/{len(trials)} ({(time.time() - t0) / 60:.0f} min) {r['name']}: "
                  f"ocena {r['rank']:.3f}, najlepsza J {r['best_J']:.3f}, najdłuższe czekanie {r['max_wait']:.0f} s",
                  flush=True)
    if not results:
        raise RuntimeError(f"Wszystkie treningi rundy {number} zakończyły się błędem.")
    return sorted(results, key=lambda r: r["rank"])


def plot_tuning(table: pd.DataFrame) -> None:
    """Pokazuje, jak każdy parametr wpłynął na ocenę w rundzie 1 (kropka = agent, kreska = mediana)."""
    data = table[table["round"] == 1]
    top = float(data["rank"].median()) * 1.15  # nieudany trening (J rzędu kilku) spłaszczyłby resztę wykresu
    outside = data.loc[data["rank"] > top, "rank"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    for ax, (key, title) in zip(axes.ravel(), PARAM_LABELS.items()):
        values = [str(v) for v in SEARCH_SPACE[key]]
        for i, v in enumerate(values):
            ys = data.loc[data[key].astype(str) == v, "rank"]
            ax.scatter([i] * len(ys), ys, color="#4c78a8", alpha=0.7)
            if len(ys):
                ax.hlines(ys.median(), i - 0.25, i + 0.25, color="#d1495b", lw=2)
        ax.set_xticks(range(len(values)), values)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("Ocena J (mniej = lepiej)")
        ax.set_ylim(float(data["rank"].min()) - 0.01, top)
    note = f" (poza skalą: J = {', '.join(f'{v:.1f}' for v in outside)})" if len(outside) else ""
    fig.suptitle(f"Runda 1 szukania: wynik agentów w zależności od parametrów{note}")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "tuning.png", dpi=130)
    plt.close(fig)


def main() -> None:
    """Punkt wejścia CLI."""
    config.setup_console()
    parser = argparse.ArgumentParser(description="Szukanie wag nagrody i hiperparametrów")
    parser.add_argument("--configs", type=int, default=48, help="liczba konfiguracji w rundzie 1")
    parser.add_argument("--keep", type=int, nargs=2, default=[8, 3], help="ile przechodzi do rundy 2 i 3")
    parser.add_argument("--episodes", type=int, nargs=3, default=[60, 150, 200], help="epizody w rundach 1-3")
    parser.add_argument("--final-seeds", type=int, default=5, help="liczba ziaren w rundzie 3")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    config.ensure_dirs()
    config.TUNING_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    traffic = [train_scenario(e) for e in range(1, max(args.episodes) + 1)] + list(config.VALIDATION_SCENARIOS)
    print(f"[tune] Przygotowuję {len(traffic)} scenariuszy ruchu...", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(scenario, *zip(*traffic)))

    rows: list[dict[str, Any]] = []

    def record(number: int, results: list[dict[str, Any]]) -> None:
        for r in results:
            params = {**r["params"], "hidden_dims": tuple(r["params"]["hidden_dims"])}
            rows.append({"round": number, **{k: v for k, v in r.items() if k != "params"}, **params})
        pd.DataFrame(rows).to_csv(config.TUNING_DIR / "wyniki.csv", index=False)

    configs = {f"k{i:02d}": p for i, p in enumerate(sample_configs(args.configs))}
    first = run_round(1, [(n, p, 0) for n, p in configs.items()], args.episodes[0], args.workers)
    record(1, first)
    plot_tuning(pd.DataFrame(rows))

    second = run_round(2, [(r["name"], configs[r["name"]], 0) for r in first[:args.keep[0]]],
                       args.episodes[1], args.workers)
    record(2, second)

    finalists = [r["name"] for r in second[:args.keep[1]]]
    trials = [(f"final_{n}_s{s}", configs[n], s) for n in finalists for s in range(1, args.final_seeds + 1)]
    third = run_round(3, trials, args.episodes[2], args.workers)
    record(3, third)

    # Konfigurację wybiera średnia po ziarnach, a dopiero w jej obrębie wybierany jest najlepszy model.
    def runs_of(name: str) -> list[dict[str, Any]]:
        return [r for r in third if r["name"].startswith(f"final_{name}_")]

    means = {n: float(np.mean([r["rank"] for r in runs_of(n)])) for n in finalists if runs_of(n)}
    winner = min(means, key=means.__getitem__)
    best = min(runs_of(winner), key=lambda r: r["best_J"])
    for n, m in sorted(means.items(), key=lambda kv: kv[1]):
        print(f"[tune] Finalista {n}: średnia ocena {m:.3f}, ziarna {[round(r['rank'], 3) for r in runs_of(n)]}")

    folder = config.TUNING_DIR / best["name"]
    shutil.copy(folder / "model.pt", config.BEST_MODEL_PATH)
    shutil.copy(folder / "log.csv", config.TRAINING_LOG_PATH)
    config.BEST_PARAMS_PATH.write_text(json.dumps(best["params"], indent=2), encoding="utf-8")
    plot_training_curve()
    print(f"[tune] Wygrywa {winner}: {best['params']}")
    print(f"[tune] Koniec po {(time.time() - t0) / 3600:.1f} h. Model: {config.BEST_MODEL_PATH}", flush=True)


if __name__ == "__main__":
    main()
