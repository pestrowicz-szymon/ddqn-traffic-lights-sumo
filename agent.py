"""Agent Double DQN napisany od zera w PyTorch: sieć Q, bufor doświadczeń i klasa agenta."""

from __future__ import annotations

import copy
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
                 hidden_dims: Sequence[int]) -> None:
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
    """Cykliczny bufor doświadczeń ``(state, action, reward, next_state, discount)``.

    ``discount`` to dyskonto całego kroku: zależy od jego długości, a dla stanu końcowego wynosi 0.
    """

    def __init__(self, capacity: int = config.BUFFER_SIZE) -> None:
        self.buffer: Deque[tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, discount: float) -> None:
        """Dodaje przejście do bufora."""
        self.buffer.append((state, action, reward, next_state, discount))

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        """Losuje partię i zwraca tensory ``(s, a, r, s', dyskonto)``."""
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

    def __init__(self, state_dim: int, n_actions: int, params: config.Params | None = None) -> None:
        self.params = params or config.Params()
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.epsilon = config.EPSILON_START
        self.min_buffer_size = max(config.MIN_BUFFER_SIZE, config.BATCH_SIZE)
        self.device = torch.device("cpu")  # 90% czasu zajmuje SUMO (procesor), a sieć jest zbyt mała na zysk z GPU

        self.q_net = QNetwork(state_dim, n_actions, self.params.hidden_dims).to(self.device)
        self.target_net = QNetwork(state_dim, n_actions, self.params.hidden_dims).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        self.avg_net = copy.deepcopy(self.q_net)  # średnia wag z ostatnich kroków: steruje stabilniej niż q_net
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.params.lr)
        self.buffer = ReplayBuffer()
        self.learn_steps = 0

    def act(self, state: np.ndarray, greedy: bool = False) -> int:
        """Wybiera akcję: w treningu epsilon-greedy siecią online, a przy ``greedy=True`` siecią uśrednioną."""
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        net = self.avg_net if greedy else self.q_net
        with torch.no_grad():
            q = net(torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def remember(self, state: np.ndarray, action: int, reward: float,
                 next_state: np.ndarray, done: bool, dt: int) -> None:
        """Zapisuje przejście (trwające ``dt`` sekund) w buforze i zmniejsza epsilon."""
        discount = 0.0 if done else self.params.gamma ** (dt / config.DELTA_TIME_S)
        self.buffer.push(state, action, reward, next_state, discount)
        self.epsilon = max(config.EPSILON_END, self.epsilon * config.EPSILON_DECAY)

    def learn(self) -> float | None:
        """Wykonuje jeden krok uczenia Double DQN. Zwraca stratę lub ``None``, gdy bufor jest za mały."""
        if len(self.buffer) < self.min_buffer_size:
            return None
        s, a, r, s2, d = self.buffer.sample(config.BATCH_SIZE, self.device)
        q = self.q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            best_a = self.q_net(s2).argmax(dim=1, keepdim=True)          # wybór akcji: sieć online
            next_q = self.target_net(s2).gather(1, best_a).squeeze(1)    # ocena akcji: sieć docelowa
            target = r + d * next_q
        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), config.GRAD_CLIP)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % config.TARGET_UPDATE_FREQ == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        with torch.no_grad():
            for avg, new in zip(self.avg_net.parameters(), self.q_net.parameters()):
                avg.lerp_(new, config.AVERAGING_RATE)
        return float(loss.item())

    def save(self, path: Path) -> None:
        """Zapisuje uśrednione wagi sieci i parametry (także nagrody) do pliku ``.pt``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "q_net": self.avg_net.state_dict(),
            "state_dim": self.state_dim,
            "n_actions": self.n_actions,
            "params": self.params.to_dict(),
        }, path)

    @classmethod
    def load(cls, path: Path) -> DQNAgent:
        """Odtwarza gotowego do użycia agenta (epsilon = 0) z pliku ``.pt``."""
        ckpt = torch.load(path, map_location="cpu")
        if "params" not in ckpt:
            raise ValueError(f"{path} pochodzi ze starej wersji projektu. Wytrenuj model ponownie (train.py).")
        agent = cls(ckpt["state_dim"], ckpt["n_actions"], config.Params.from_dict(ckpt["params"]))
        for net in (agent.q_net, agent.target_net, agent.avg_net):
            net.load_state_dict(ckpt["q_net"])
        agent.epsilon = 0.0
        return agent
