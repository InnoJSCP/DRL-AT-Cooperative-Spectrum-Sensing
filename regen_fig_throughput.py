"""Regenerate the throughput-vs-traffic-intensity figure (perfect SP/reporting,
AWGN) as a 10-seed mean +/- 95% CI plot, matching the methodology
already used for Table III's headline 'Perfect-info thpt.' row (seeds 1-10).

The previous fig4_throughput.png was a single deterministic curve with
no seed averaging or CI; this version shows a 10-seed mean with shaded
confidence intervals, alongside the sensing-error figure.
"""
import numpy as np, json, time
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mdp_env import ThresholdEnv
from agents import DQNAgent
from perf import normalized_perf
from env import Pf_of_lambda, Pd_of_lambda, N

K = 50
S_DIM = 5
lam_grid = np.linspace(N*0.95, N*1.10, K)
gamma_p_lin = 10**(-15/10.0)

def train_agent_dr(kind, episodes, ep_len=20, seed=0, domain_randomize=True, **env_kwargs):
    env = ThresholdEnv(K=K, seed=seed, domain_randomize=domain_randomize, **env_kwargs)
    agent = DQNAgent(S_DIM, K, kind=kind, seed=seed)
    for ep in range(episodes):
        s = env.reset()
        for t in range(ep_len):
            a = agent.act(s)
            s2, r, done, perf = env.step(a)
            agent.store(s, a, r, s2)
            agent.learn()
            s = s2
    return agent

def policy(agent, rho_hat, gamma_hat_lin, P_sp_e, P_r_e, Pe_prev=0.25):
    gamma_dB = 10*np.log10(gamma_hat_lin)
    s = np.array([rho_hat, gamma_dB/30.0, P_sp_e, P_r_e, Pe_prev], dtype=np.float32)
    with torch.no_grad():
        q = agent.q(torch.tensor(s).unsqueeze(0))
        return lam_grid[int(q.argmax(dim=1).item())]

def mep_threshold(rho, gamma_lin):
    Pf = Pf_of_lambda(lam_grid); Pd = Pd_of_lambda(lam_grid, gamma_lin)
    Pe = (1-rho)*Pf + rho*(1-Pd)
    return lam_grid[np.argmin(Pe)]

SEEDS = list(range(1, 11))  # seeds 1-10, matching Table III's headline result
rho_range = np.arange(0.1, 0.85, 0.05)

drl_curves, mep_curves = [], []
for seed in SEEDS:
    t0 = time.time()
    agent = train_agent_dr('d3qn', episodes=800, seed=seed)
    drl_r, mep_r = [], []
    for rho in rho_range:
        lam_d = policy(agent, rho, gamma_p_lin, 0.0, 0.0)
        lam_m = mep_threshold(rho, gamma_p_lin)
        drl_r.append(normalized_perf(rho, lam_d, gamma_p_lin, 0.0, 0.0)['Rnorm'])
        mep_r.append(normalized_perf(rho, lam_m, gamma_p_lin, 0.0, 0.0)['Rnorm'])
    drl_curves.append(drl_r)
    mep_curves.append(mep_r)
    print(f"seed {seed}: done in {time.time()-t0:.1f}s")

drl_curves = np.array(drl_curves)  # (10, 15)
mep_curves = np.array(mep_curves)  # (10, 15)

json.dump({
    "rho": rho_range.tolist(),
    "drl_curves_per_seed": drl_curves.tolist(),
    "mep_curves_per_seed": mep_curves.tolist(),
    "seeds": SEEDS,
}, open("fig_throughput_multiseed.json", "w"))

drl_mean = drl_curves.mean(axis=0); drl_std = drl_curves.std(axis=0, ddof=1)
mep_mean = mep_curves.mean(axis=0); mep_std = mep_curves.std(axis=0, ddof=1)
n = drl_curves.shape[0]
tcrit = 2.262  # t(0.975, df=9)
ci_drl = tcrit * drl_std / np.sqrt(n)
ci_mep = tcrit * mep_std / np.sqrt(n)

plt.figure(figsize=(5.0, 3.6))
plt.plot(rho_range, mep_mean, color="#b3261e", lw=1.8, marker="o", ms=3, label="MEP (10-seed mean)")
plt.fill_between(rho_range, mep_mean - ci_mep, mep_mean + ci_mep, color="#b3261e", alpha=0.18)
plt.plot(rho_range, drl_mean, color="#1f4e8c", lw=1.8, marker="s", ms=3, label="DRL-AT (10-seed mean)")
plt.fill_between(rho_range, drl_mean - ci_drl, drl_mean + ci_drl, color="#1f4e8c", alpha=0.18)
plt.xlabel(r"Traffic intensity $\rho$")
plt.ylabel(r"Normalized throughput $R_{norm}$")
plt.title("Throughput vs. traffic intensity, 10-seed mean $\\pm$ 95% CI")
plt.legend(loc="upper right", fontsize=8)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("fig4_throughput_multiseed.png", dpi=220)
plt.close()
print("Saved fig4_throughput_multiseed.png")
print("Across all rho, mean DRL-AT Rnorm:", round(float(drl_mean.mean()), 4),
      "mean MEP Rnorm:", round(float(mep_mean.mean()), 4))
