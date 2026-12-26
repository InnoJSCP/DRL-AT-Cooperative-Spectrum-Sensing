"""Policy-gradient (REINFORCE with baseline) agent over the same discretized
K=50 threshold action set, same state s_t, same reward r_t (Eq. reward) as D3QN.
Added to test whether the paper's "no measurable advantage" finding is specific
to value-based DRL (D3QN) or extends to a policy-gradient method."""
import numpy as np
import torch
import torch.nn as nn
import random


class PolicyNet(nn.Module):
    def __init__(self, s_dim, K, hidden=(128, 64)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim, hidden[0]), nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
            nn.Linear(hidden[1], K),
        )

    def forward(self, x):
        return self.net(x)  # logits


class ValueNet(nn.Module):
    def __init__(self, s_dim, hidden=(128, 64)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim, hidden[0]), nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
            nn.Linear(hidden[1], 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ReinforceAgent:
    """REINFORCE with a learned state-value baseline (A2C-style advantage),
    single-step bandit-like credit assignment matching the MDP's effectively
    memoryless per-frame reward structure (gamma_d=0.99 return still computed
    over the fixed 20-step episode for consistency with the D3QN protocol)."""

    def __init__(self, s_dim, K, lr_pi=3e-4, lr_v=1e-3, gamma=0.99, seed=0, entropy_coef=0.01):
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        self.K = K
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.pi = PolicyNet(s_dim, K)
        self.v = ValueNet(s_dim)
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), lr=lr_pi)
        self.opt_v = torch.optim.Adam(self.v.parameters(), lr=lr_v)
        self.reset_episode()

    def reset_episode(self):
        self.log_probs = []
        self.entropies = []
        self.values = []
        self.rewards = []
        self.states = []

    def act(self, s):
        st = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
        logits = self.pi(st)
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample()
        self.log_probs.append(dist.log_prob(a).squeeze(0))
        self.entropies.append(dist.entropy().squeeze(0))
        self.values.append(self.v(st).squeeze(0))
        return int(a.item())

    def act_greedy(self, s):
        with torch.no_grad():
            st = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
            logits = self.pi(st)
            return int(logits.argmax(dim=1).item())

    def store_reward(self, r):
        self.rewards.append(r)

    def episode_returns(self):
        R = 0.0
        returns = []
        for r in reversed(self.rewards):
            R = r + self.gamma * R
            returns.insert(0, R)
        return returns

    def finish_episode(self, batch_episodes=4, _buf=None):
        """Variance-reduced REINFORCE: accumulate `batch_episodes` episodes'
        worth of (log_prob, value, return) triples before taking a gradient
        step, rather than updating after every single 20-step episode."""
        returns = self.episode_returns()
        if not hasattr(self, '_ep_buf'):
            self._ep_buf = {'log_probs': [], 'entropies': [], 'values': [], 'returns': [], 'n': 0}
        self._ep_buf['log_probs'].extend(self.log_probs)
        self._ep_buf['entropies'].extend(self.entropies)
        self._ep_buf['values'].extend(self.values)
        self._ep_buf['returns'].extend(returns)
        self._ep_buf['n'] += 1
        self.reset_episode()
        if self._ep_buf['n'] < batch_episodes:
            return
        returns_t = torch.tensor(self._ep_buf['returns'], dtype=torch.float32)
        values = torch.stack(self._ep_buf['values'])
        advantage = (returns_t - values.detach())
        if advantage.numel() > 1:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
        log_probs = torch.stack(self._ep_buf['log_probs'])
        entropies = torch.stack(self._ep_buf['entropies'])
        pi_loss = -(log_probs * advantage).mean() - self.entropy_coef * entropies.mean()
        v_loss = ((returns_t - values) ** 2).mean()
        self.opt_pi.zero_grad(); pi_loss.backward(); self.opt_pi.step()
        self.opt_v.zero_grad(); v_loss.backward(); self.opt_v.step()
        self._ep_buf = {'log_probs': [], 'entropies': [], 'values': [], 'returns': [], 'n': 0}
