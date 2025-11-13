"""
DQN Work Sample: CartPole-v1 Training Demo
-----------------------------------------
This script demonstrates my Deep Q-Network implementation style using PyTorch
and OpenAI Gym. It includes:

- Experience replay buffer
- Target network updates (soft update)
- Epsilon-greedy exploration schedule
- Gradient clipping for stability
- Training/evaluation loops with logging

Run: `python DQN_Work_Sample_CartPole.py`
Requirements: torch, gymnasium (or gym), numpy
"""

import math
import random
from collections import deque, namedtuple
from dataclasses import dataclass
from typing import Deque, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    import gymnasium as gym
except ImportError:  # gymnasium not installed
    import gym


Transition = namedtuple("Transition", ["state", "action", "reward", "next_state", "done"])


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.capacity = capacity
        self.buffer: Deque[Transition] = deque(maxlen=capacity)

    def push(self, *args) -> None:
        self.buffer.append(Transition(*args))

    def sample(self, batch_size: int) -> Transition:
        batch = random.sample(self.buffer, batch_size)
        return Transition(*zip(*batch))

    def __len__(self) -> int:
        return len(self.buffer)


@dataclass
class DQNConfig:
    env_id: str = "CartPole-v1"
    gamma: float = 0.99
    batch_size: int = 64
    lr: float = 1e-3
    max_episodes: int = 400
    target_update_tau: float = 5e-3  # soft update factor
    buffer_size: int = 100_000
    start_training_after: int = 1_000
    train_freq: int = 4
    max_steps_per_episode: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: int = 20_000  # steps
    grad_clip_norm: float = 1.0
    seed: int = 42


class DQNAgent:
    def __init__(self, config: DQNConfig):
        set_seed(config.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.env = gym.make(config.env_id)
        self.eval_env = gym.make(config.env_id)
        self.state_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.n

        self.q_network = QNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_network = QNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=config.lr)
        self.replay_buffer = ReplayBuffer(config.buffer_size)

        self.config = config
        self.global_step = 0
        self.epsilon = config.epsilon_start

    def select_action(self, state: np.ndarray) -> int:
        self.global_step += 1
        # Linear decay for epsilon
        decay = self.config.epsilon_decay
        self.epsilon = self.config.epsilon_end + (self.config.epsilon_start - self.config.epsilon_end) * math.exp(
            -1.0 * self.global_step / decay
        )

        if random.random() < self.epsilon:
            return self.env.action_space.sample()
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return int(q_values.argmax(dim=1).item())

    def soft_update(self) -> None:
        tau = self.config.target_update_tau
        for target_param, param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)

    def train_step(self) -> None:
        if len(self.replay_buffer) < self.config.batch_size:
            return

        transitions = self.replay_buffer.sample(self.config.batch_size)
        state_batch = torch.as_tensor(np.array(transitions.state), dtype=torch.float32, device=self.device)
        action_batch = torch.as_tensor(transitions.action, dtype=torch.int64, device=self.device).unsqueeze(1)
        reward_batch = torch.as_tensor(transitions.reward, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_state_batch = torch.as_tensor(np.array(transitions.next_state), dtype=torch.float32, device=self.device)
        done_batch = torch.as_tensor(transitions.done, dtype=torch.float32, device=self.device).unsqueeze(1)

        current_q = self.q_network(state_batch).gather(1, action_batch)
        with torch.no_grad():
            next_q = self.target_network(next_state_batch).max(dim=1, keepdim=True)[0]
            target_q = reward_batch + self.config.gamma * (1 - done_batch) * next_q

        loss = nn.functional.smooth_l1_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()

        self.soft_update()

    def train(self) -> Tuple[list, list]:
        rewards_per_episode = []
        losses = []

        for episode in range(1, self.config.max_episodes + 1):
            state, info = self.env.reset(seed=self.config.seed)
            episode_reward = 0.0

            for _ in range(self.config.max_steps_per_episode):
                action = self.select_action(state)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                self.replay_buffer.push(state, action, reward, next_state, done)
                state = next_state
                episode_reward += reward

                if self.global_step > self.config.start_training_after and self.global_step % self.config.train_freq == 0:
                    self.train_step()

                if done:
                    break

            rewards_per_episode.append(episode_reward)

            if episode % 10 == 0:
                avg_reward = np.mean(rewards_per_episode[-10:])
                print(
                    f"Episode {episode:03d} | Avg Reward (last 10): {avg_reward:6.2f} | "
                    f"Buffer: {len(self.replay_buffer):5d} | Epsilon: {self.epsilon:0.3f}"
                )

        return rewards_per_episode, losses

    def evaluate(self, episodes: int = 10) -> float:
        rewards = []
        for _ in range(episodes):
            state, info = self.eval_env.reset(seed=self.config.seed)
            total_reward = 0.0
            done = False
            while not done:
                state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
                with torch.no_grad():
                    action = self.q_network(state_tensor).argmax(dim=1).item()
                next_state, reward, terminated, truncated, _ = self.eval_env.step(action)
                done = terminated or truncated
                total_reward += reward
                state = next_state
            rewards.append(total_reward)
        return float(np.mean(rewards))


if __name__ == "__main__":
    config = DQNConfig()
    agent = DQNAgent(config)
    training_rewards, _ = agent.train()
    eval_reward = agent.evaluate()
    print(f"\nEvaluation reward over 10 episodes: {eval_reward:.2f}")
