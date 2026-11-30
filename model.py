"""SAC and the adaptive entropy scheduler shared by all experiments."""

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal


@dataclass
class SACConfig:
    hidden_dim: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    batch_size: int = 256
    buffer_size: int = 1_000_000
    initial_alpha: float = 1.0
    log_std_min: float = -20.0
    log_std_max: float = 2.0


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, config):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, config.hidden_dim), nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim), nn.ReLU(),
        )
        self.mean = nn.Linear(config.hidden_dim, action_dim)
        self.log_std = nn.Linear(config.hidden_dim, action_dim)
        self.log_std_min = config.log_std_min
        self.log_std_max = config.log_std_max

    def sample(self, state):
        features = self.backbone(state)
        mean = self.mean(features)
        log_std = self.log_std(features).clamp(self.log_std_min, self.log_std_max)
        distribution = Normal(mean, log_std.exp())
        z = distribution.rsample()
        action = torch.tanh(z)
        log_prob = distribution.log_prob(z)
        log_prob -= 2 * (math.log(2) - z - F.softplus(-2 * z))
        return action, log_prob.sum(dim=-1, keepdim=True), torch.tanh(mean)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, config):
        super().__init__()

        def build_q():
            return nn.Sequential(
                nn.Linear(state_dim + action_dim, config.hidden_dim), nn.ReLU(),
                nn.Linear(config.hidden_dim, config.hidden_dim), nn.ReLU(),
                nn.Linear(config.hidden_dim, 1),
            )

        self.q1, self.q2 = build_q(), build_q()

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.q1(x), self.q2(x)


class ReplayBuffer:
    def __init__(self, state_dim, action_dim, capacity, device):
        self.capacity, self.device = capacity, device
        self.ptr = self.size = 0
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)

    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        indices = np.random.randint(0, self.size, size=batch_size)
        return tuple(torch.as_tensor(x[indices], device=self.device) for x in
                     (self.states, self.actions, self.rewards, self.next_states, self.dones))

    def __len__(self):
        return self.size


class AES:
    def __init__(self, initial_alpha=1.0, q=0.9, beta=0.95, kappa=1.0,
                 alpha_min=1e-4, alpha_max=1.0):
        self.alpha, self.q, self.beta, self.kappa = initial_alpha, q, beta, kappa
        self.alpha_min, self.alpha_max = alpha_min, alpha_max
        self.t, self.cumulative_proxy = 0, 0.0
        self.raw_proxy = 0.0
        self.ema_proxy = None

    @torch.no_grad()
    def update(self, td_error1, td_error2):
        errors = torch.cat([td_error1.abs().flatten(), td_error2.abs().flatten()])
        self.raw_proxy = torch.quantile(errors.float(), self.q).item()
        self.ema_proxy = (self.raw_proxy if self.ema_proxy is None else
                          self.beta * self.ema_proxy + (1 - self.beta) * self.raw_proxy)
        self.t += 1
        self.cumulative_proxy += self.ema_proxy
        self.alpha = float(np.clip(self.kappa * math.sqrt(self.cumulative_proxy / self.t),
                                   self.alpha_min, self.alpha_max))


class SAC:
    def __init__(self, state_dim, action_dim, config, device, use_aes=False):
        self.config, self.device, self.use_aes = config, device, use_aes
        self.actor = Actor(state_dim, action_dim, config).to(device)
        self.critic = Critic(state_dim, action_dim, config).to(device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr)
        if use_aes:
            self.aes = AES(initial_alpha=config.initial_alpha)
        else:
            self.target_entropy = -float(action_dim)
            self.log_alpha = torch.tensor(math.log(config.initial_alpha), device=device, requires_grad=True)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.alpha_lr)

    @property
    def alpha(self):
        return self.aes.alpha if self.use_aes else self.log_alpha.detach().exp()

    @torch.no_grad()
    def select_action(self, state, deterministic=False):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, _, mean_action = self.actor.sample(state)
        return (mean_action if deterministic else action).squeeze(0).cpu().numpy()

    def update(self, batch):
        state, action, reward, next_state, done = batch
        with torch.no_grad():
            next_action, next_log_prob, _ = self.actor.sample(next_state)
            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target = reward + self.config.gamma * (1 - done) * (
                torch.min(target_q1, target_q2) - self.alpha * next_log_prob)
        q1, q2 = self.critic(state, action)
        if self.use_aes:
            td_error1, td_error2 = target - q1.detach(), target - q2.detach()
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critic.requires_grad_(False)
        new_action, log_prob, _ = self.actor.sample(state)
        q1_pi, q2_pi = self.critic(state, new_action)
        actor_loss = (self.alpha * log_prob - torch.min(q1_pi, q2_pi)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critic.requires_grad_(True)

        if self.use_aes:
            self.aes.update(td_error1, td_error2)
        else:
            alpha_loss = -(self.log_alpha.exp() * (log_prob.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.lerp_(param, self.config.tau)
        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item()}
