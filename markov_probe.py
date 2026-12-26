import numpy as np, json, torch, time
from agents import DQNAgent
from perf import normalized_perf, reward
from env import N, Pf_of_lambda, Pd_of_lambda

np.random.seed(0)
K = 50
lam_grid = np.linspace(N*0.95, N*1.10, K)
gamma_p_lin = 10**(-15/10.0)

class MarkovTraffic:
    """First-order two-state Markov PU process with stationary occupancy rho and
    persistence p_stay (P(H_t=H_{t-1})). rho is NOT directly observable; only the
    binary decision history is. p_stay controls how much real temporal structure
    exists for a memory-aware policy to exploit."""
    def __init__(self, rho=0.5, p_stay=0.9, rng=None):
        self.rho = rho
        self.p_stay = p_stay
        self.rng = rng or np.random.default_rng(0)
        self.H = 1 if self.rng.random() < rho else 0

    def step(self):
        if self.rng.random() < self.p_stay:
            pass  # stay
        else:
            self.H = 1 - self.H
        return self.H

class CondFreqEstimator:
    """Realistic, deployable rho estimator that conditions on the previous observed
    decision (running conditional frequency table) -- exploits first-order structure
    WITHOUT being told the transition matrix. Fair non-oracle upgrade to plain EWMA."""
    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.p_given = {0: 0.5, 1: 0.5}  # P(H_t=1 | H_{t-1}=k), online EWMA per branch

    def update(self, H_prev, H_obs):
        self.p_given[H_prev] = (1-self.alpha)*self.p_given[H_prev] + self.alpha*H_obs

    def predict(self, H_prev):
        return self.p_given[H_prev]

def mep_threshold(rho_hat, gamma_lin):
    Pf = Pf_of_lambda(lam_grid); Pd = Pd_of_lambda(lam_grid, gamma_lin)
    Pe = (1-rho_hat)*Pf + rho_hat*(1-Pd)
    return lam_grid[np.argmin(Pe)]

# ---------------- Train a DRL agent with H_{t-1} explicitly in its state ----------------
class MarkovEnv:
    """Training env: state = [EWMA rho_hat, H_prev, gamma_dB/30, P_sp_e, P_r_e, Pe_prev]."""
    def __init__(self, seed=0, p_stay_range=(0.55, 0.97), rho_range=(0.2,0.8), gamma_range_dB=(-20,-10)):
        self.rng = np.random.default_rng(seed)
        self.p_stay_range = p_stay_range
        self.rho_range = rho_range
        self.gamma_range_dB = gamma_range_dB

    def reset(self):
        self.rho = self.rng.uniform(*self.rho_range)
        self.p_stay = self.rng.uniform(*self.p_stay_range)
        self.traffic = MarkovTraffic(self.rho, self.p_stay, rng=self.rng)
        self.gamma_dB = self.rng.uniform(*self.gamma_range_dB)
        self.gamma_lin = 10**(self.gamma_dB/10.0)
        self.rho_hat = self.rho
        self.H_prev = self.traffic.H
        self.Pe_prev = 0.25
        return self._obs()

    def _obs(self):
        return np.array([self.rho_hat, float(self.H_prev), self.gamma_dB/30.0, 0.0, 0.0, self.Pe_prev], dtype=np.float32)

    def step(self, a_idx):
        lam = lam_grid[a_idx]
        H_true = self.traffic.H  # current true state used for reward (perfect eval, imperfect estimate feeds state)
        r, perf = reward(self.rho, lam, self.gamma_lin, 0.0, 0.0)
        self.Pe_prev = perf['Pe']
        H_next = self.traffic.step()
        self.rho_hat = 0.95*self.rho_hat + 0.05*H_next
        self.H_prev = H_next
        return self._obs(), r, False, perf

def train(seed, episodes=800, ep_len=20):
    env = MarkovEnv(seed=seed)
    agent = DQNAgent(6, K, kind='d3qn', seed=seed)
    for ep in range(episodes):
        s = env.reset()
        for t in range(ep_len):
            a = agent.act(s)
            s2, r, done, perf = env.step(a)
            agent.store(s, a, r, s2)
            agent.learn()
            s = s2
    return agent

def policy(agent, rho_hat, H_prev, gamma_lin, Pe_prev=0.25):
    gamma_dB = 10*np.log10(gamma_lin)
    s = np.array([rho_hat, float(H_prev), gamma_dB/30.0, 0.0, 0.0, Pe_prev], dtype=np.float32)
    with torch.no_grad():
        q = agent.q(torch.tensor(s).unsqueeze(0))
        return lam_grid[int(q.argmax(dim=1).item())]

print("=== Training memory-aware D3QN (state includes H_{t-1}) on Markov-persistent traffic ===")
t0=time.time()
agent = train(seed=1)
print('trained in', round(time.time()-t0,1), 's')

# ---------------- Evaluation: strong persistence, rho=0.5, fixed SNR ----------------
def run_eval(p_stay, n_frames=4000, seed=123):
    rng = np.random.default_rng(seed)
    traffic = MarkovTraffic(rho=0.5, p_stay=p_stay, rng=rng)
    ewma_rho = 0.5
    condfreq = CondFreqEstimator(alpha=0.05)
    H_prev = traffic.H
    r_ewma_mep, r_condfreq_mep, r_drl = [], [], []
    for t in range(n_frames):
        H_true = traffic.H
        # MEP + plain EWMA (no persistence awareness)
        lam1 = mep_threshold(ewma_rho, gamma_p_lin)
        p1 = normalized_perf(0.5, lam1, gamma_p_lin, 0.0, 0.0)
        # MEP + conditional-frequency estimator (exploits H_prev, still just MEP formula)
        rho_pred = condfreq.predict(H_prev)
        lam2 = mep_threshold(rho_pred, gamma_p_lin)
        p2 = normalized_perf(0.5, lam2, gamma_p_lin, 0.0, 0.0)
        # DRL, state includes H_prev directly
        lam3 = policy(agent, ewma_rho, H_prev, gamma_p_lin)
        p3 = normalized_perf(0.5, lam3, gamma_p_lin, 0.0, 0.0)
        r_ewma_mep.append(p1['Rnorm']); r_condfreq_mep.append(p2['Rnorm']); r_drl.append(p3['Rnorm'])
        H_next = traffic.step()
        ewma_rho = 0.95*ewma_rho + 0.05*H_next
        condfreq.update(H_prev, H_next)
        H_prev = H_next
    return dict(ewma_mep=np.mean(r_ewma_mep), condfreq_mep=np.mean(r_condfreq_mep), drl=np.mean(r_drl))

results = {}
for p_stay in [0.5, 0.7, 0.85, 0.95, 0.98]:
    res = run_eval(p_stay)
    results[p_stay] = res
    print(f"p_stay={p_stay}: EWMA-MEP={res['ewma_mep']:.4f}  CondFreq-MEP={res['condfreq_mep']:.4f}  DRL(H_prev-aware)={res['drl']:.4f}")

json.dump(results, open('markov_probe.json','w'))
print("DONE")
