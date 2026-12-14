"""Pętla treningowa Double DQN (SUMO bez GUI). Najlepszy model wybierany jest na stałych scenariuszach walidacyjnych."""

from __future__ import annotations

import argparse
import random
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402
from agent import DQNAgent  # noqa: E402
from environment import TrafficLightEnv  # noqa: E402
from evaluate import SCORE_METRICS, baseline_policy, run_episode, score  # noqa: E402
from progress import Progress  # noqa: E402
from traffic_generator import scenario, train_scenario  # noqa: E402


@dataclass
class TrainingRun:
    """Stan jednego treningu. Można go zapisać na dysk i później kontynuować (używa tego ``tune.py``)."""

    params: config.Params
    seed: int
    reference: list[dict[str, float]]          # metryki programu SUMO na scenariuszach walidacyjnych
    agent: DQNAgent
    episode: int = 0
    best_score: float = float("inf")
    log: list[dict[str, float]] = field(default_factory=list)
    best_metrics: dict[str, float] = field(default_factory=dict)


def start_run(params: config.Params, seed: int) -> TrainingRun:
    """Przygotowuje trening: mierzy program SUMO na walidacji i dobiera do niego skalę nagrody.

    Skala sprawia, że niezależnie od wag typowa nagroda programu SUMO wynosi ok. -1 na krok, dzięki czemu
    ten sam krok uczenia (LR) ma sens dla różnych zestawów wag.
    """
    reference = [run_episode(baseline_policy, params, s, p)[0] for s, p in config.VALIDATION_SCENARIOS]
    params = replace(params, reward_scale=1.0 / float(np.mean([m["mean_cost"] for m in reference])))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    probe = TrafficLightEnv(params)
    agent = DQNAgent(probe.observation_space.shape[0], int(probe.action_space.n), params)
    return TrainingRun(params, seed, reference, agent)


def validate(run: TrainingRun) -> dict[str, float]:
    """Sprawdza agenta (bez losowych akcji) na scenariuszach walidacyjnych. Zwraca średnie metryki i ocenę J.

    Najgorszy scenariusz jest pomijany: pojedynczy zator zdarza się każdej polityce (także heurystyce i programowi
    SUMO) i zaburzałby wybór modelu. Zator w dwóch scenariuszach obciąża już ocenę.
    """
    results = [run_episode(lambda env, state: run.agent.act(state, greedy=True), run.params, s, p)[0]
               for s, p in config.VALIDATION_SCENARIOS]
    scored = sorted(((score(m, ref), m) for m, ref in zip(results, run.reference)), key=lambda x: x[0])[:-1]
    out = {k: float(np.mean([m[k] for _, m in scored])) for k in SCORE_METRICS}
    out["J"] = float(np.mean([j for j, _ in scored]))
    return out


def train(run: TrainingRun, until_episode: int, model_path: Path, log_path: Path, name: str = "train",
          verbose: bool = True) -> TrainingRun:
    """Prowadzi trening do epizodu ``until_episode``; najlepszy model zapisuje w ``model_path``."""
    agent = run.agent
    env = TrafficLightEnv(run.params)
    first = run.episode
    progress = Progress(until_episode - first, name) if verbose else None
    try:
        while run.episode < until_episode:
            t0 = time.time()
            run.episode += 1
            traffic_seed, period = train_scenario(run.episode)
            state, _ = env.reset(options={"route_file": scenario(traffic_seed, period),
                                          "sumo_seed": traffic_seed + 10_000 * run.seed})
            total, losses, switches, done = 0.0, [], 0, False
            while not done:
                action = agent.act(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                agent.remember(state, action, reward, next_state, terminated, info["dt"])
                loss = agent.learn()
                if loss is not None:
                    losses.append(loss)
                state = next_state
                total += reward
                switches += int(info["switched"])
            m = env.episode_metrics()
            env.close()  # libsumo pozwala na jedną symulację naraz, a walidacja uruchamia własną
            row = {"episode": run.episode, "seed": traffic_seed, "period": period, "reward": total,
                   "mean_wait": m["mean_wait"], "max_wait": m["max_wait"], "mean_queue": m["mean_queue"],
                   "loss": float(np.mean(losses)) if losses else float("nan"), "epsilon": agent.epsilon,
                   "switches": switches}

            marker = ""
            due = run.episode % config.VALIDATE_EVERY == 0 and run.episode >= config.VALIDATE_FROM
            if due or run.episode == until_episode:
                val = validate(run)
                row.update({f"val_{k}": v for k, v in val.items()})
                marker = f" | walidacja J={val['J']:.3f}, najdł. {val['max_wait']:.0f} s"
                if val["J"] < run.best_score:
                    run.best_score, run.best_metrics = val["J"], val
                    agent.save(model_path)
                    marker += " [zapisano najlepszy model]"
            row["time_s"] = time.time() - t0
            run.log.append(row)
            pd.DataFrame(run.log).to_csv(log_path, index=False)
            if progress is not None:
                progress.update(run.episode - first)
            if verbose or marker:
                print(f"[{name}] Epizod {run.episode:>4}/{until_episode} | nagroda {total:8.1f} | "
                      f"czekanie śr. {m['mean_wait']:6.1f} s, najdł. {m['max_wait']:5.0f} s | "
                      f"eps {agent.epsilon:.2f} | {row['time_s']:.0f} s{marker}", flush=True)
    finally:
        env.close()
    return run


def plot_training_curve(log_path: Path = config.TRAINING_LOG_PATH, out: Path = config.TRAINING_CURVE_PATH) -> None:
    """Rysuje przebieg uczenia: ocenę walidacyjną J, nagrodę, najdłuższe czekanie i stratę sieci."""
    df = pd.read_csv(log_path)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    if "val_J" in df:
        val = df.dropna(subset=["val_J"])
        axes[0, 0].plot(val["episode"], val["val_J"], marker="o", ms=4, label="agent RL")
        axes[0, 0].axhline(1.0, color="gray", ls="--", label="program SUMO")
        axes[0, 0].legend()
    axes[0, 0].set_title("Ocena J na walidacji (mniej = lepiej)")
    for ax, (col, title) in zip(axes.ravel()[1:], [("reward", "Nagroda w epizodzie (zależy też od natężenia ruchu)"),
                                                   ("max_wait", "Najdłuższe czekanie w epizodzie treningowym [s]"),
                                                   ("loss", "Strata Hubera")]):
        ax.plot(df["episode"], df[col], alpha=0.35, label="epizod")
        ax.plot(df["episode"], df[col].rolling(10, min_periods=1).mean(), label="średnia krocząca (10)")
        ax.set_title(title)
        ax.legend()
    for ax in axes.ravel():
        ax.set_xlabel("Epizod")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    """Punkt wejścia CLI."""
    config.setup_console()
    torch.set_num_threads(1)  # sieć jest tak mała, że synchronizacja wielu wątków tylko spowalnia
    parser = argparse.ArgumentParser(description="Trening agenta Double DQN (SUMO)")
    parser.add_argument("--episodes", type=int, default=config.DEFAULT_EPISODES)
    parser.add_argument("--seed", type=int, default=0, help="ziarno inicjalizacji sieci i losowych akcji")
    parser.add_argument("--params", type=Path, default=config.BEST_PARAMS_PATH,
                        help="plik JSON z wagami nagrody i hiperparametrami (domyślnie wynik tune.py)")
    parser.add_argument("--length", type=int, default=None, help="skrócony czas epizodu [s] (do testów)")
    args = parser.parse_args()
    if args.length:
        config.EPISODE_LENGTH_S = args.length
    config.ensure_dirs()
    params = config.load_params(args.params)
    print(f"[train] Parametry: {params}")
    run = start_run(params, args.seed)
    try:
        train(run, args.episodes, config.BEST_MODEL_PATH, config.TRAINING_LOG_PATH)
    except KeyboardInterrupt:
        print("[train] Przerwano przez użytkownika, zapisuję dotychczasowe wyniki.")
    run.agent.save(config.LAST_MODEL_PATH)
    if run.log:
        plot_training_curve()
    print(f"[train] Zakończono. Najlepsza ocena J = {run.best_score:.3f}, model: {config.BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
