"""Pętla treningowa Double DQN (SUMO bez GUI). Zapisuje log CSV, najlepszy model i wykres krzywej uczenia."""

from __future__ import annotations

import argparse
import random
import time
from collections import deque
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
from traffic_generator import generate_routes  # noqa: E402

LOG_COLUMNS = ["episode", "seed", "period", "reward", "mean_wait", "mean_queue", "loss", "epsilon",
               "switches", "arrived", "time_s"]


def plot_training_curve(log_path: Path = config.TRAINING_LOG_PATH, out: Path = config.TRAINING_CURVE_PATH) -> None:
    """Rysuje krzywą uczenia (nagroda, czas oczekiwania, kolejka, strata) na podstawie logu CSV."""
    if not log_path.exists():
        return
    df = pd.read_csv(log_path)
    if df.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (col, title) in zip(axes.ravel(), [("reward", "Nagroda całkowita"),
                                               ("mean_wait", "Średni czas oczekiwania [s]"),
                                               ("mean_queue", "Średnia długość kolejki [poj.]"),
                                               ("loss", "Strata (Huber)")]):
        ax.plot(df["episode"], df[col], alpha=0.35, label="epizod")
        ax.plot(df["episode"], df[col].rolling(10, min_periods=1).mean(), label="średnia krocząca (10)")
        ax.set_title(title)
        ax.set_xlabel("Epizod")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)


def train(episodes: int, seed: int) -> None:
    """Trenuje agenta przez ``episodes`` epizodów, każdy z innym losowym ruchem drogowym."""
    config.ensure_dirs()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    env = TrafficLightEnv(use_gui=False, agent_control=True)
    agent = DQNAgent(env.observation_space.shape[0], int(env.action_space.n))
    print(f"[train] Wymiar stanu: {agent.state_dim}, liczba akcji (faz zielonych): {agent.n_actions}, "
          f"urządzenie: {agent.device}")

    route_file = config.ROUTES_DIR / "train_current.rou.xml"
    best_score = -float("inf")
    recent: deque[float] = deque(maxlen=config.BEST_MODEL_WINDOW)
    rows: list[dict[str, float]] = []
    config.TRAINING_LOG_PATH.write_text(",".join(LOG_COLUMNS) + "\n", encoding="utf-8")

    try:
        for ep in range(1, episodes + 1):
            t0 = time.time()
            ep_seed = config.TRAIN_BASE_SEED + ep
            if ep_seed == config.TEST_SEED:
                ep_seed += 100_000
            period = rng.uniform(*config.TRAIN_PERIOD_RANGE)
            env.close()  # SUMO blokuje plik tras – zamknij przed nadpisaniem
            generate_routes(ep_seed, period, output=route_file)

            state, _ = env.reset(options={"route_file": route_file, "sumo_seed": ep_seed})
            total_reward, losses, queues, done = 0.0, [], [], False
            switches, info = 0, {}
            while not done:
                action = agent.act(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                agent.remember(state, action, reward, next_state, terminated)
                loss = agent.learn()
                if loss is not None:
                    losses.append(loss)
                state = next_state
                total_reward += reward
                queues.append(info["queue"])
                switches += int(info["switched"])

            row = {
                "episode": ep, "seed": ep_seed, "period": round(period, 3), "reward": total_reward,
                "mean_wait": env.mean_wait_episode, "mean_queue": float(np.mean(queues)),
                "loss": float(np.mean(losses)) if losses else float("nan"), "epsilon": agent.epsilon,
                "switches": switches, "arrived": info.get("arrived", 0), "time_s": time.time() - t0,
            }
            rows.append(row)
            pd.DataFrame([row])[LOG_COLUMNS].to_csv(config.TRAINING_LOG_PATH, mode="a", header=False, index=False)

            recent.append(total_reward)
            score = float(np.mean(recent)) if ep >= config.BEST_MODEL_WINDOW else -float("inf")
            marker = ""
            if score > best_score:
                best_score = score
                agent.save(config.BEST_MODEL_PATH)
                marker = " [zapisano najlepszy model]"
            agent.save(config.LAST_MODEL_PATH)
            print(f"[train] Epizod {ep:>4}/{episodes} | nagroda {total_reward:9.2f} | "
                  f"czas oczek. {row['mean_wait']:7.2f} s | kolejka {row['mean_queue']:6.2f} | "
                  f"loss {row['loss']:.4f} | eps {agent.epsilon:.3f} | {row['time_s']:.0f} s{marker}")
            if ep % 5 == 0:
                plot_training_curve()
    except KeyboardInterrupt:
        print("[train] Przerwano przez użytkownika – zapisuję dotychczasowe wyniki.")
    finally:
        env.close()
        if not config.BEST_MODEL_PATH.exists():
            agent.save(config.BEST_MODEL_PATH)
        plot_training_curve()
        print(f"[train] Zakończono. Najlepszy model: {config.BEST_MODEL_PATH}, wykres: {config.TRAINING_CURVE_PATH}")


def main() -> None:
    """Punkt wejścia CLI."""
    config.setup_console()
    parser = argparse.ArgumentParser(description="Trening agenta Double DQN (SUMO + TraCI)")
    parser.add_argument("--episodes", type=int, default=config.DEFAULT_EPISODES)
    parser.add_argument("--seed", type=int, default=0, help="ziarno inicjalizacji PyTorch/NumPy")
    parser.add_argument("--length", type=int, default=None, help="skrócony czas epizodu [s] (do testów)")
    args = parser.parse_args()
    if args.length:
        config.EPISODE_LENGTH_S = args.length
    train(args.episodes, args.seed)


if __name__ == "__main__":
    main()
