"""Recurrent, larger-state D3QN variant: instead of receiving MEP's own hand-smoothed
EWMA/point SNR estimate, this agent receives a raw window of the last W per-frame
observations (binary PU-traffic persistence proxy and instantaneous noisy SNR) through
a GRU, letting it build its own temporal representation -- the agent architecture
that gives DRL a recurrent network
and a richer/historical state while MEP remains a memoryless, single-point-estimate
threshold. Tested under first-order Markov PU persistence (where temporal structure
exists) at the same p_stay sweep as the paper's existing Markov probe,
now with full multi-seed statistics instead of a single representative seed.
"""
import numpy as np, json, torch, time
import torch.nn as nn
import random
from perf import normalized_perf, reward
from env import N, Pf_of_lambda, Pd_of_lambda
from scipy.stats import ttest_rel, wilcoxon

K = 50
lam_grid = np.linspace(N * 0.95, N * 1.10, K)
gamma_p_lin = 10 ** (-15 / 10.0)
W = 8  # history window length fed to the GRU


class MarkovTraffic:
    def __init__(self, rho=0.5, p_stay=0.9, rng=None):
        self.rho = rho
        self.p_stay = p_stay
        self.rng = rng or np.random.default_rng(0)
        self.H = 1 if self.rng.random() < rho else 0

    def step(self):
        if self.rng.random() >= self.p_stay:
            self.H = 1 - self.H
        return self.H


class CondFreqEstimator:
    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.p_given = {0: 0.5, 1: 0.5}

    def update(self, H_prev, H_obs):
        self.p_given[H_prev] = (1 - self.alpha) * self.p_given[H_prev] + self.alpha * H_obs

    def predict(self, H_prev):
        return self.p_given[H_prev]


def mep_threshold(rho_hat, gamma_lin):
    Pf = Pf_of_lambda(lam_grid); Pd = Pd_of_lambda(lam_grid, gamma_lin)
    Pe = (1 - rho_hat) * Pf + rho_hat * (1 - Pd)
    return lam_grid[np.argmin(Pe)]


class GRUDuelingNet(nn.Module):
    """Input: sequence of W raw per-frame observations [H_obs, gamma_hat_dB/30].
    A GRU builds its own temporal summary (replacing the hand-designed EWMA);
    the summary plus static extras (P_sp_e, P_r_e, Pe_prev) feed dueling V/A heads."""

    def __init__(self, seq_feat_dim=2, extra_dim=3, hidden=32, K=K):
        super().__init__()
        self.gru = nn.GRU(input_size=seq_feat_dim, hidden_size=hidden, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden + extra_dim, 64), nn.ReLU())
        self.V = nn.Linear(64, 1)
        self.A = nn.Linear(64, K)

    def forward(self, seq, extra):
        _, h_n = self.gru(seq)
        h = h_n.squeeze(0)
        x = torch.cat([h, extra], dim=-1)
        x = self.fc(x)
        V = self.V(x)
        A = self.A(x)
        return V + (A - A.mean(dim=1, keepdim=True))


class GRUAgent:
    def __init__(self, lr=5e-4, gamma=0.99, buf_size=10000, B=64, target_update=100,
                 eps_init=1.0, eps_min=0.01, eps_decay=0.995, seed=0):
        torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        self.K = K
        self.gamma = gamma
        self.B = B
        self.target_update = target_update
        self.eps = eps_init
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.q = GRUDuelingNet()
        self.qt = GRUDuelingNet()
        self.qt.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        from collections import deque
        self.buf = deque(maxlen=buf_size)
        self.steps = 0

    def act(self, seq, extra):
        if random.random() < self.eps:
            return random.randrange(self.K)
        with torch.no_grad():
            seq_t = torch.tensor(np.array(seq), dtype=torch.float32).unsqueeze(0)
            extra_t = torch.tensor(np.array(extra), dtype=torch.float32).unsqueeze(0)
            q = self.q(seq_t, extra_t)
            return int(q.argmax(dim=1).item())

    def act_greedy(self, seq, extra):
        with torch.no_grad():
            seq_t = torch.tensor(np.array(seq), dtype=torch.float32).unsqueeze(0)
            extra_t = torch.tensor(np.array(extra), dtype=torch.float32).unsqueeze(0)
            q = self.q(seq_t, extra_t)
            return int(q.argmax(dim=1).item())

    def store(self, seq, extra, a, r, seq2, extra2):
        self.buf.append((seq, extra, a, r, seq2, extra2))

    def learn(self):
        self.steps += 1
        self.eps = max(self.eps_min, self.eps * self.eps_decay)
        if len(self.buf) < self.B:
            return
        batch = random.sample(self.buf, self.B)
        seq, extra, a, r, seq2, extra2 = zip(*batch)
        seq = torch.tensor(np.array(seq), dtype=torch.float32)
        extra = torch.tensor(np.array(extra), dtype=torch.float32)
        a = torch.tensor(a, dtype=torch.int64)
        r = torch.tensor(r, dtype=torch.float32)
        seq2 = torch.tensor(np.array(seq2), dtype=torch.float32)
        extra2 = torch.tensor(np.array(extra2), dtype=torch.float32)
        with torch.no_grad():
            a2 = self.q(seq2, extra2).argmax(dim=1)
            q2 = self.qt(seq2, extra2).gather(1, a2.unsqueeze(1)).squeeze(1)
            y = r + self.gamma * q2
        qsa = self.q(seq, extra).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = ((y - qsa) ** 2).mean()
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        if self.steps % self.target_update == 0:
            self.qt.load_state_dict(self.q.state_dict())


class RecurrentMarkovEnv:
    """Training env: agent observes the RAW window of [H_obs, noisy-gamma] for the
    last W frames (no EWMA smoothing supplied), plus static extras; MEP throughout
    this probe still only ever sees a single current-frame point estimate."""

    def __init__(self, seed=0, p_stay_range=(0.55, 0.97), rho_range=(0.2, 0.8),
                 gamma_range_dB=(-20, -10), snr_noise_dB=1.5):
        self.rng = np.random.default_rng(seed)
        self.p_stay_range = p_stay_range
        self.rho_range = rho_range
        self.gamma_range_dB = gamma_range_dB
        self.snr_noise_dB = snr_noise_dB

    def reset(self):
        self.rho = self.rng.uniform(*self.rho_range)
        self.p_stay = self.rng.uniform(*self.p_stay_range)
        self.traffic = MarkovTraffic(self.rho, self.p_stay, rng=self.rng)
        self.gamma_dB = self.rng.uniform(*self.gamma_range_dB)
        self.gamma_lin = 10 ** (self.gamma_dB / 10.0)
        self.Pe_prev = 0.25
        self.hist = [[float(self.traffic.H), self._noisy_gamma_dB() / 30.0] for _ in range(W)]
        return self._obs()

    def _noisy_gamma_dB(self):
        return self.gamma_dB + self.rng.normal(0, self.snr_noise_dB)

    def _obs(self):
        extra = np.array([0.0, 0.0, self.Pe_prev], dtype=np.float32)  # P_sp_e, P_r_e, Pe_prev
        return np.array(self.hist, dtype=np.float32), extra

    def step(self, a_idx):
        lam = lam_grid[a_idx]
        r, perf = reward(self.rho, lam, self.gamma_lin, 0.0, 0.0)
        self.Pe_prev = perf['Pe']
        H_next = self.traffic.step()
        self.hist.pop(0)
        self.hist.append([float(H_next), self._noisy_gamma_dB() / 30.0])
        return self._obs()[0], self._obs()[1], r, perf


def train(seed, episodes=800, ep_len=20):
    env = RecurrentMarkovEnv(seed=seed)
    agent = GRUAgent(seed=seed)
    for ep in range(episodes):
        seq, extra = env.reset()
        for t in range(ep_len):
            a = agent.act(seq, extra)
            seq2, extra2, r, perf = env.step(a)
            agent.store(seq, extra, a, r, seq2, extra2)
            agent.learn()
            seq, extra = seq2, extra2
    return agent


def policy_gru(agent, hist, Pe_prev=0.25):
    extra = np.array([0.0, 0.0, Pe_prev], dtype=np.float32)
    a = agent.act_greedy(np.array(hist, dtype=np.float32), extra)
    return lam_grid[a]


def run_eval(agent, p_stay, n_frames=4000, seed=123, snr_noise_dB=1.5, gamma_dB_true=-15.0):
    rng = np.random.default_rng(seed)
    traffic = MarkovTraffic(rho=0.5, p_stay=p_stay, rng=rng)
    ewma_rho = 0.5
    condfreq = CondFreqEstimator(alpha=0.05)
    H_prev = traffic.H
    gamma_lin_true = 10 ** (gamma_dB_true / 10.0)
    hist = [[float(H_prev), (gamma_dB_true + rng.normal(0, snr_noise_dB)) / 30.0] for _ in range(W)]
    r_ewma_mep, r_condfreq_mep, r_gru = [], [], []
    for t in range(n_frames):
        lam1 = mep_threshold(ewma_rho, gamma_lin_true)
        p1 = normalized_perf(0.5, lam1, gamma_lin_true, 0.0, 0.0)
        rho_pred = condfreq.predict(H_prev)
        lam2 = mep_threshold(rho_pred, gamma_lin_true)
        p2 = normalized_perf(0.5, lam2, gamma_lin_true, 0.0, 0.0)
        lam3 = policy_gru(agent, hist)
        p3 = normalized_perf(0.5, lam3, gamma_lin_true, 0.0, 0.0)
        r_ewma_mep.append(p1['Rnorm']); r_condfreq_mep.append(p2['Rnorm']); r_gru.append(p3['Rnorm'])
        H_next = traffic.step()
        ewma_rho = 0.95 * ewma_rho + 0.05 * H_next
        condfreq.update(H_prev, H_next)
        H_prev = H_next
        hist.pop(0)
        hist.append([float(H_next), (gamma_dB_true + rng.normal(0, snr_noise_dB)) / 30.0])
    return dict(ewma_mep=float(np.mean(r_ewma_mep)), condfreq_mep=float(np.mean(r_condfreq_mep)),
                gru=float(np.mean(r_gru)))


if __name__ == '__main__':
    SEEDS = list(range(1, 6))  # 5 training seeds (matches baseline/ablation convention)
    p_stays = [0.5, 0.7, 0.85, 0.95, 0.98]
    per_seed = {p: {'ewma_mep': [], 'condfreq_mep': [], 'gru': []} for p in p_stays}

    print("=== Recurrent (GRU), raw-history D3QN vs memoryless MEP, Markov PU persistence ===")
    for seed in SEEDS:
        t0 = time.time()
        agent = train(seed=seed)
        for p in p_stays:
            res = run_eval(agent, p, seed=1000 + seed)
            for k in ('ewma_mep', 'condfreq_mep', 'gru'):
                per_seed[p][k].append(res[k])
        print(f"seed {seed} trained+evaluated in {time.time()-t0:.1f}s: "
              + ' '.join(f"p={p}:gru={per_seed[p]['gru'][-1]:.4f}" for p in p_stays))

    summary = {}
    for p in p_stays:
        gru = np.array(per_seed[p]['gru'])
        mep = np.array(per_seed[p]['ewma_mep'])
        cf = np.array(per_seed[p]['condfreq_mep'])
        gap_vs_mep = 100 * (gru - mep) / mep
        gap_vs_cf = 100 * (gru - cf) / cf
        n = len(gru)
        t_stat, p_t = ttest_rel(gru, mep)
        try:
            w_stat, p_w = wilcoxon(gru - mep)
        except ValueError:
            p_w = float('nan')
        summary[str(p)] = {
            'ewma_mep_mean': float(mep.mean()), 'condfreq_mep_mean': float(cf.mean()),
            'gru_mean': float(gru.mean()),
            'gap_vs_mep_pct_mean': float(gap_vs_mep.mean()), 'gap_vs_mep_pct_std': float(gap_vs_mep.std(ddof=1)),
            'gap_vs_condfreq_pct_mean': float(gap_vs_cf.mean()),
            'p_ttest_vs_mep': float(p_t), 'p_wilcoxon_vs_mep': float(p_w),
            'per_seed_gru': gru.tolist(),
        }
        print(f"p_stay={p}: EWMA-MEP={mep.mean():.4f} CondFreq-MEP={cf.mean():.4f} "
              f"GRU-D3QN={gru.mean():.4f}  gap-vs-MEP={gap_vs_mep.mean():.3f}% (p={p_t:.4f})")

    json.dump(summary, open('recurrent_probe_results.json', 'w'), indent=2)
    print("DONE")
