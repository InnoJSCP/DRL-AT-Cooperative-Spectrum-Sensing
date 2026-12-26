import numpy as np
import torch
import torch.nn as nn
import random
from collections import deque

DEVICE = 'cpu'

class DuelingNet(nn.Module):
    def __init__(self, s_dim, K, hidden=(128,64)):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(s_dim, hidden[0]), nn.ReLU(),
                                   nn.Linear(hidden[0], hidden[1]), nn.ReLU())
        self.V = nn.Linear(hidden[1], 1)
        self.A = nn.Linear(hidden[1], K)

    def forward(self, x):
        h = self.body(x)
        V = self.V(h)
        A = self.A(h)
        return V + (A - A.mean(dim=1, keepdim=True))

class PlainNet(nn.Module):
    def __init__(self, s_dim, K, hidden=(128,64)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(s_dim, hidden[0]), nn.ReLU(),
                                  nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
                                  nn.Linear(hidden[1], K))
    def forward(self, x):
        return self.net(x)

class ReplayBuffer:
    def __init__(self, cap=10000):
        self.buf = deque(maxlen=cap)
    def push(self, *args):
        self.buf.append(args)
    def sample(self, B):
        batch = random.sample(self.buf, B)
        s,a,r,s2 = zip(*batch)
        return (torch.tensor(np.array(s), dtype=torch.float32),
                torch.tensor(a, dtype=torch.int64),
                torch.tensor(r, dtype=torch.float32),
                torch.tensor(np.array(s2), dtype=torch.float32))
    def __len__(self):
        return len(self.buf)

class DQNAgent:
    """kind in {'d3qn','dueling_only','double_only','dqn','qlearn'}
    d3qn = dueling architecture + double-Q targets (proposed)
    dueling_only = dueling architecture, standard (non-double) targets
    double_only = plain architecture, double-Q targets
    dqn = plain architecture, standard targets (ablation baseline)
    qlearn = tabular Q-learning (11-bin discretized state)
    """
    def __init__(self, s_dim, K, kind='d3qn', lr=5e-4, gamma=0.99, buf_size=10000, B=64,
                 target_update=100, eps_init=1.0, eps_min=0.01, eps_decay=0.995, seed=0):
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        self.kind = kind
        self.K = K
        self.gamma = gamma
        self.B = B
        self.target_update = target_update
        self.eps = eps_init
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.double = kind in ('d3qn', 'double_only')
        self.dueling = kind in ('d3qn', 'dueling_only')
        NetCls = DuelingNet if self.dueling else PlainNet
        self.q = NetCls(s_dim, K)
        self.qt = NetCls(s_dim, K)
        self.qt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buf = ReplayBuffer(buf_size)
        self.steps = 0
        # tabular q-learning fallback
        self.qtable = None
        if kind == 'qlearn':
            self.qtable = {}
            self.alpha_tab = 0.1

    def _discretize(self, s):
        return tuple(np.round(s, 1))

    def act(self, s):
        if random.random() < self.eps:
            return random.randrange(self.K)
        if self.kind == 'qlearn':
            key = self._discretize(s)
            qv = self.qtable.get(key, np.zeros(self.K))
            return int(np.argmax(qv))
        with torch.no_grad():
            q = self.q(torch.tensor(s, dtype=torch.float32).unsqueeze(0))
            return int(q.argmax(dim=1).item())

    def store(self, s, a, r, s2):
        if self.kind == 'qlearn':
            key = self._discretize(s); key2 = self._discretize(s2)
            qv = self.qtable.setdefault(key, np.zeros(self.K))
            qv2 = self.qtable.get(key2, np.zeros(self.K))
            qv[a] += self.alpha_tab*(r + self.gamma*np.max(qv2) - qv[a])
        else:
            self.buf.push(s, a, r, s2)

    def learn(self):
        self.steps += 1
        self.eps = max(self.eps_min, self.eps*self.eps_decay)
        if self.kind == 'qlearn':
            return
        if len(self.buf) < self.B:
            return
        s, a, r, s2 = self.buf.sample(self.B)
        with torch.no_grad():
            if self.double:
                a2 = self.q(s2).argmax(dim=1)
                q2 = self.qt(s2).gather(1, a2.unsqueeze(1)).squeeze(1)
            else:
                q2 = self.qt(s2).max(dim=1).values
            y = r + self.gamma*q2
        qsa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = ((y-qsa)**2).mean()
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        if self.steps % self.target_update == 0:
            self.qt.load_state_dict(self.q.state_dict())
