import numpy as np, json, torch, time
from agents import DQNAgent
from perf import normalized_perf, reward
from env import N, Pf_of_lambda, Pd_of_lambda

K = 50
lam_grid = np.linspace(N*0.95, N*1.10, K)
gamma_p_lin = 10**(-15/10.0)

class SemiMarkovTraffic:
    """Two-state process where sojourn time in each state is drawn from a heavy-tailed
    (discretized Pareto) distribution instead of the geometric holding time implied by a
    first-order Markov chain. This creates higher-order structure: the correct
    predictor of a state change depends on run-length (how long the current state has
    lasted), which a first-order table conditioned on H_{t-1} alone cannot represent --
    geometric holding times are memoryless (constant hazard), Pareto holding times are not
    (hazard rate depends on elapsed time), so a first-order lookup is structurally blind to
    exactly the information that matters here."""
    def __init__(self, rho=0.5, alpha_pareto=1.5, xm=3, rng=None):
        self.rho = rho
        self.alpha_pareto = alpha_pareto  # shape: smaller = heavier tail
        self.xm = xm  # minimum sojourn length (frames)
        self.rng = rng or np.random.default_rng(0)
        self.H = 1 if self.rng.random() < rho else 0
        self.run_length = 0
        self.sojourn_target = self._draw_sojourn()

    def _draw_sojourn(self):
        u = self.rng.random()
        return int(self.xm * (1 - u) ** (-1.0 / self.alpha_pareto))

    def step(self):
        self.run_length += 1
        if self.run_length >= self.sojourn_target:
            self.H = 1 - self.H
            self.run_length = 0
            self.sojourn_target = self._draw_sojourn()
        return self.H, self.run_length


class RunLengthCondFreq:
    """Fair analytical comparator: a table indexed on (H_{t-1}, bucketed run-length),
    still non-learned, still trivial to implement -- extends the paper's first-order
    CondFreq-MEP to condition on run-length as well, giving MEP-family methods access
    to exactly the same order of information DRL-AT's extended state receives below.
    Uses count-based incremental averaging (not a fixed-alpha EWMA) so that rarely-visited
    (H_prev, bucket) cells converge to their true conditional mean rather than staying
    noisy indefinitely -- a fixed-alpha EWMA under-samples sparse cells and was found, on
    inspection, to sometimes underperform even the less-informed first-order table for
    exactly this reason."""
    def __init__(self, buckets=(1, 3, 6, 12, 24)):
        self.buckets = buckets
        self.sum = {}
        self.count = {}

    def _bucket(self, run_length):
        for i, b in enumerate(self.buckets):
            if run_length <= b:
                return i
        return len(self.buckets)

    def update(self, H_prev, run_length, H_obs):
        key = (H_prev, self._bucket(run_length))
        self.sum[key] = self.sum.get(key, 0.0) + H_obs
        self.count[key] = self.count.get(key, 0) + 1

    def predict(self, H_prev, run_length):
        key = (H_prev, self._bucket(run_length))
        c = self.count.get(key, 0)
        if c == 0:
            return 0.5
        return self.sum[key] / c


def mep_threshold(rho_hat, gamma_lin):
    Pf = Pf_of_lambda(lam_grid)
    Pd = Pd_of_lambda(lam_grid, gamma_lin)
    Pe = (1 - rho_hat) * Pf + rho_hat * (1 - Pd)
    return lam_grid[np.argmin(Pe)]


# ---------------- DRL training with run-length in the state ----------------
class SemiMarkovEnv:
    """Training env: state = [EWMA rho_hat, H_prev, run_length (normalized), gamma_dB/30,
    P_sp_e, P_r_e, Pe_prev]. Run-length is capped/normalized so the network sees a bounded
    continuous feature rather than an unbounded integer."""
    def __init__(self, seed=0, alpha_range=(0.8, 3.0), rho_range=(0.2, 0.8), gamma_range_dB=(-20, -10)):
        self.rng = np.random.default_rng(seed)
        self.alpha_range = alpha_range
        self.rho_range = rho_range
        self.gamma_range_dB = gamma_range_dB

    def reset(self):
        self.rho = self.rng.uniform(*self.rho_range)
        alpha_pareto = self.rng.uniform(*self.alpha_range)
        self.traffic = SemiMarkovTraffic(rho=self.rho, alpha_pareto=alpha_pareto, rng=self.rng)
        self.gamma_dB = self.rng.uniform(*self.gamma_range_dB)
        self.gamma_lin = 10 ** (self.gamma_dB / 10.0)
        self.rho_hat = self.rho
        self.H_prev = self.traffic.H
        self.run_length = 0
        self.Pe_prev = 0.25
        return self._obs()

    def _obs(self):
        rl_norm = min(self.run_length, 30) / 30.0
        return np.array([self.rho_hat, float(self.H_prev), rl_norm, self.gamma_dB / 30.0,
                          0.0, 0.0, self.Pe_prev], dtype=np.float32)

    def step(self, a_idx):
        lam = lam_grid[a_idx]
        r, perf = reward(self.rho, lam, self.gamma_lin, 0.0, 0.0)
        self.Pe_prev = perf['Pe']
        H_next, run_length_next = self.traffic.step()
        self.rho_hat = 0.95 * self.rho_hat + 0.05 * H_next
        self.H_prev = H_next
        self.run_length = run_length_next
        return self._obs(), r, False, perf


def train(seed, episodes=800, ep_len=20):
    env = SemiMarkovEnv(seed=seed)
    agent = DQNAgent(7, K, kind='d3qn', seed=seed)
    for ep in range(episodes):
        s = env.reset()
        for t in range(ep_len):
            a = agent.act(s)
            s2, r, done, perf = env.step(a)
            agent.store(s, a, r, s2)
            agent.learn()
            s = s2
    return agent


def policy(agent, rho_hat, H_prev, run_length, gamma_lin, Pe_prev=0.25):
    gamma_dB = 10 * np.log10(gamma_lin)
    rl_norm = min(run_length, 30) / 30.0
    s = np.array([rho_hat, float(H_prev), rl_norm, gamma_dB / 30.0, 0.0, 0.0, Pe_prev], dtype=np.float32)
    with torch.no_grad():
        q = agent.q(torch.tensor(s).unsqueeze(0))
        return lam_grid[int(q.argmax(dim=1).item())]


def run_eval(agent, alpha_pareto, n_frames=8000, warmup=2000, seed=123):
    rng = np.random.default_rng(seed)
    traffic = SemiMarkovTraffic(rho=0.5, alpha_pareto=alpha_pareto, rng=rng)
    ewma_rho = 0.5
    condfreq = RunLengthCondFreq()
    firstorder_sum = {}; firstorder_cnt = {}
    H_prev = traffic.H
    run_length = 0
    r_ewma, r_condfreq_rl, r_condfreq_1st, r_drl = [], [], [], []
    for t in range(n_frames):
        # EWMA-MEP (no temporal structure at all)
        lam1 = mep_threshold(ewma_rho, gamma_p_lin)
        p1 = normalized_perf(0.5, lam1, gamma_p_lin, 0.0, 0.0)
        # Run-length-aware CondFreq-MEP (fair: same info as DRL-AT below)
        rho_pred_rl = condfreq.predict(H_prev, run_length)
        lam2 = mep_threshold(rho_pred_rl, gamma_p_lin)
        p2 = normalized_perf(0.5, lam2, gamma_p_lin, 0.0, 0.0)
        # First-order-only CondFreq-MEP (the paper's existing Sec. VII baseline)
        c = firstorder_cnt.get(H_prev, 0)
        rho_pred_1st = (firstorder_sum.get(H_prev, 0.0) / c) if c > 0 else 0.5
        lam3 = mep_threshold(rho_pred_1st, gamma_p_lin)
        p3 = normalized_perf(0.5, lam3, gamma_p_lin, 0.0, 0.0)
        # DRL-AT, run-length-aware state
        lam4 = policy(agent, ewma_rho, H_prev, run_length, gamma_p_lin)
        p4 = normalized_perf(0.5, lam4, gamma_p_lin, 0.0, 0.0)

        # only record post-warmup, once tables have had time to populate
        if t >= warmup:
            r_ewma.append(p1['Rnorm']); r_condfreq_rl.append(p2['Rnorm'])
            r_condfreq_1st.append(p3['Rnorm']); r_drl.append(p4['Rnorm'])

        H_next, run_length_next = traffic.step()
        ewma_rho = 0.95 * ewma_rho + 0.05 * H_next
        condfreq.update(H_prev, run_length, H_next)
        firstorder_sum[H_prev] = firstorder_sum.get(H_prev, 0.0) + H_next
        firstorder_cnt[H_prev] = firstorder_cnt.get(H_prev, 0) + 1
        H_prev = H_next
        run_length = run_length_next
    return dict(ewma=np.mean(r_ewma), condfreq_rl=np.mean(r_condfreq_rl),
                condfreq_1st=np.mean(r_condfreq_1st), drl=np.mean(r_drl))


if __name__ == '__main__':
    SEEDS = [1, 2, 3, 4, 5]
    alphas_test = [3.0, 2.0, 1.5, 1.2, 1.0]  # decreasing alpha = heavier tail = more structure
    results = {a: {'ewma': [], 'condfreq_rl': [], 'condfreq_1st': [], 'drl': []} for a in alphas_test}

    print("=== Higher-order temporal structure probe: semi-Markov (heavy-tailed sojourn) traffic ===")
    for seed in SEEDS:
        t0 = time.time()
        agent = train(seed=seed)
        print(f'seed {seed} trained ({time.time()-t0:.1f}s)', flush=True)
        for a in alphas_test:
            res = run_eval(agent, a, seed=100 + seed)
            for k in res:
                results[a][k].append(res[k])
            print(f'  alpha={a}: ewma={res["ewma"]:.4f} condfreq_1st={res["condfreq_1st"]:.4f} '
                  f'condfreq_rl={res["condfreq_rl"]:.4f} drl={res["drl"]:.4f}', flush=True)

    json.dump(results, open('higher_order_probe.json', 'w'), indent=2)
    print("DONE")
