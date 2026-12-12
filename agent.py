"""Agent Double DQN napisany od zera w PyTorch: sieć Q, bufor doświadczeń i klasa agenta."""

from __future__ import annotations

import random
from collections import deque
from pathlib import Path
from typing import Deque, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class QNetwork(nn.Module):
    """Perceptron wielowarstwowy (Linear + LayerNorm + ReLU) zwracający wartości Q dla każdej akcji."""

    def __init__(self, state_dim: int, n_actions: int,
                 hidden_dims: Sequence[int] = config.HIDDEN_DIMS) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = state_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Przepuszcza partię stanów przez sieć."""
        return self.net(x)


class ReplayBuffer:
    """Cykliczny bufor doświadczeń ``(state, action, reward, next_state, done)``."""

    def __init__(self, capacity: int = config.BUFFER_SIZE) -> None:
        self.buffer: Deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool) -> None:
        """Dodaje przejście do bufora."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        """Losuje partię i zwraca tensory ``(s, a, r, s', done)``."""
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (
            torch.as_tensor(np.stack(s), dtype=torch.float32, device=device),
            torch.as_tensor(a, dtype=torch.int64, device=device),
            torch.as_tensor(r, dtype=torch.float32, device=device),
            torch.as_tensor(np.stack(s2), dtype=torch.float32, device=device),
            torch.as_tensor(d, dtype=torch.float32, device=device),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """Agent Double DQN z polityką epsilon-greedy, stratą Hubera i twardą aktualizacją sieci docelowej."""

    def __init__(self, state_dim: int, n_actions: int, lr: float = config.LR,
                 gamma: float = config.GAMMA, batch_size: int = config.BATCH_SIZE,
                 buffer_size: int = config.BUFFER_SIZE, epsilon_start: float = config.EPSILON_START,
                 epsilon_end: float = config.EPSILON_END, epsilon_decay: float = config.EPSILON_DECAY,
                 target_update_freq: int = config.TARGET_UPDATE_FREQ,
                 hidden_dims: Sequence[int] = config.HIDDEN_DIMS,
                 min_buffer_size: int = config.MIN_BUFFER_SIZE) -> None:
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.min_buffer_size = max(min_buffer_size, batch_size)
        self.hidden_dims = tuple(hidden_dims)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.q_net = QNetwork(state_dim, n_actions, hidden_dims).to(self.device)
        self.target_net = QNetwork(state_dim, n_actions, hidden_dims).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.learn_steps = 0

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        """Wybiera akcję polityką epsilon-greedy (lub zachłannie, gdy ``greedy=True``)."""
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            q = self.q_net(torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def remember(self, state: np.ndarray, action: int, reward: float,
                 next_state: np.ndarray, done: bool) -> None:
        """Zapisuje przejście w buforze i zmniejsza epsilon."""
        self.buffer.push(state, action, reward, next_state, done)
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def learn(self) -> float | None:
        """Wykonuje jeden krok uczenia Double DQN. Zwraca stratę lub ``None``, gdy bufor jest za mały."""
        if len(self.buffer) < self.min_buffer_size:
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch_size, self.device)
        q = self.q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            best_a = self.q_net(s2).argmax(dim=1, keepdim=True)          # wybór akcji: sieć online
            next_q = self.target_net(s2).gather(1, best_a).squeeze(1)    # ocena akcji: sieć docelowa
            target = r + self.gamma * (1.0 - d) * next_q
        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), config.GRAD_CLIP)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return float(loss.item())

    def save(self, path: Path) -> None:
        """Zapisuje wagi sieci i metadane do pliku ``.pt``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "state_dim": self.state_dim,
            "n_actions": self.n_actions,
            "hidden_dims": self.hidden_dims,
            "epsilon": self.epsilon,
        }, path)

    def load(self, path: Path) -> None:
        """Wczytuje wagi sieci z pliku ``.pt``."""
        ckpt = torch.load(path, map_location=self.device)
        if ckpt["state_dim"] != self.state_dim or ckpt["n_actions"] != self.n_actions:
            raise ValueError("Wymiary zapisanego modelu nie zgadzają się ze środowiskiem.")
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.epsilon = float(ckpt.get("epsilon", self.epsilon))
