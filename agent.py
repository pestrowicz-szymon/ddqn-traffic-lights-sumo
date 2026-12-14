"""Agent Double DQN napisany od zera w PyTorch: sieć Q, bufor doświadczeń i klasa agenta."""

from __future__ import annotations

import copy
import random
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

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

    def __init__(self, state_dim: int, capacity: int = config.BUFFER_SIZE) -> None:
        self.capacity, self.size, self.position = capacity, 0, 0
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.discounts = np.zeros(capacity, dtype=np.float32)

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, discount: float) -> None:
        """Dodaje przejście do bufora (najstarsze jest nadpisywane)."""
        i = self.position
        self.states[i], self.next_states[i] = state, next_state
        self.actions[i], self.rewards[i], self.discounts[i] = action, reward, discount
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        """Losuje partię i zwraca tensory ``(s, a, r, s', dyskonto)``."""
        i = np.random.randint(0, self.size, batch_size)
        return tuple(torch.from_numpy(x[i]).to(device)
                     for x in (self.states, self.actions, self.rewards, self.next_states, self.discounts))

    def __len__(self) -> int:
        return self.size


class DQNAgent:
    """Agent Double DQN z polityką epsilon-greedy, stratą Hubera i twardą aktualizacją sieci docelowej."""

    def __init__(self, state_dim: int, n_actions: int, params: config.Params | None = None,
                 buffer_size: int = config.BUFFER_SIZE) -> None:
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
        self.buffer = ReplayBuffer(state_dim, buffer_size)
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


class NetworkAgents:
    """Zespół agentów Double DQN: jedno skrzyżowanie = jedna sieć i jedna pamięć doświadczeń.

    ``share`` to waga kosztu sąsiadów w nagrodzie: 0 = agenci niezależni, każdy dba tylko o swoje skrzyżowanie.
    ``cooperative`` oznacza, że agenci widzą też nadjeżdżające auta i sytuację u sąsiadów.
    """

    def __init__(self, dims: list[tuple[int, int]], scales: list[float], params: config.Params,
                 cooperative: bool, share: float, buffer_size: int = config.NET_BUFFER_SIZE) -> None:
        self.params, self.cooperative, self.share = params, cooperative, share
        self.agents = [DQNAgent(state_dim, n_actions, replace(params, reward_scale=scale), buffer_size)
                       for (state_dim, n_actions), scale in zip(dims, scales)]

    def save(self, path: Path) -> None:
        """Zapisuje wszystkie sieci (uśrednione wagi) w jednym pliku."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "nets": [a.avg_net.state_dict() for a in self.agents],
            "dims": [(a.state_dim, a.n_actions) for a in self.agents],
            "scales": [a.params.reward_scale for a in self.agents],
            "params": self.params.to_dict(), "cooperative": self.cooperative, "share": self.share,
        }, path)

    @classmethod
    def load(cls, path: Path) -> NetworkAgents:
        """Odtwarza gotowy do użycia zespół agentów."""
        c = torch.load(path, map_location="cpu")
        team = cls(c["dims"], c["scales"], config.Params.from_dict(c["params"]), c["cooperative"], c["share"], 1)
        for agent, weights in zip(team.agents, c["nets"]):
            agent.avg_net.load_state_dict(weights)
            agent.q_net.load_state_dict(weights)
            agent.epsilon = 0.0
        return team
