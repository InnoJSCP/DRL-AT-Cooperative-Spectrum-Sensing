"""
Held-out / independent generalization test : additional
validation under varying channel conditions and independent test scenarios.

The paper's existing evaluation (Table II, Sec. V "Reproducibility") is
deterministic in-distribution evaluation: DRL-AT is trained AND evaluated
under the same domain-randomization range (rho in [0.1,0.8], gamma_p in
[-20,-10] dB). This script closes that gap directly: DRL-AT is trained only
on a restricted TRAIN sub-range and evaluated on a disjoint HELD-OUT
sub-range it never saw during training -- an out-of-distribution
generalization test. MEP needs no training and is evaluated identically at
every point, so it is the natural reference for what "no generalization gap"
would look like.
"""
import json, time
import numpy as np

from mdp_env import ThresholdEnv
from agents import DQNAgent
from perf import normalized_perf
from env import Pf_of_lambda, Pd_of_lambda, N

K = 50
lam_grid = np.linspace(N*0.95, N*1.10, K)

# disjoint train / held-out sub-ranges, each half of the paper's original
# domain-randomization range (rho in [0.1,0.8], gamma_p in [-20,-10] dB)
TRAIN_RHO = (0.10, 0.45)
HELDOUT_RHO = (0.45, 0.80)
TRAIN_GAMMA_DB = (-20.0, -15.0)
HELDOUT_GAMMA_DB = (-15.0, -10.0)

SEEDS = list(range(1, 6))  # 5-seed budget, matching this paper's other secondary checks


def train_agent(seed):
    env = ThresholdEnv(K=K, seed=seed, domain_randomize=True,
                        rho_range=TRAIN_RHO, gamma_range_dB=TRAIN_GAMMA_DB)
    agent = DQNAgent(5, K, kind='d3qn', seed=seed)
    for ep in range(800):
        s = env.reset()
        for t in range(20):
            a = agent.act(s)
            s2, r, done, perf = env.step(a)
            agent.store(s, a, r, s2)
            agent.learn()
            s = s2
    return agent


def drl_policy(agent, rho_hat, gamma_hat_lin, Pe_prev=0.25):
    import torch
    gamma_dB = 10*np.log10(gamma_hat_lin)
    s = np.array([rho_hat, gamma_dB/30.0, 0.0, 0.0, Pe_prev], dtype=np.float32)
    with torch.no_grad():
        q = agent.q(torch.tensor(s).unsqueeze(0))
        return lam_grid[int(q.argmax(dim=1).item())]


def mep_threshold(rho, gamma_lin):
    Pf = Pf_of_lambda(lam_grid); Pd = Pd_of_lambda(lam_grid, gamma_lin)
    Pe = (1-rho)*Pf + rho*(1-Pd)
    return lam_grid[np.argmin(Pe)]


rho_grid_in = np.linspace(TRAIN_RHO[0]+0.03, TRAIN_RHO[1]-0.03, 6)
rho_grid_out = np.linspace(HELDOUT_RHO[0]+0.03, HELDOUT_RHO[1]-0.03, 6)
gamma_grid_in_dB = np.linspace(TRAIN_GAMMA_DB[0]+0.5, TRAIN_GAMMA_DB[1]-0.5, 4)
gamma_grid_out_dB = np.linspace(HELDOUT_GAMMA_DB[0]+0.5, HELDOUT_GAMMA_DB[1]-0.5, 4)

results = {"in_distribution": [], "held_out": []}

for seed in SEEDS:
    t0 = time.time()
    agent = train_agent(seed)

    for label, rho_grid, gamma_grid_dB in [
        ("in_distribution", rho_grid_in, gamma_grid_in_dB),
        ("held_out", rho_grid_out, gamma_grid_out_dB),
    ]:
        for rho in rho_grid:
            for gamma_dB in gamma_grid_dB:
                gamma_lin = 10**(gamma_dB/10.0)
                lam_d = drl_policy(agent, rho, gamma_lin)
                lam_m = mep_threshold(rho, gamma_lin)
                perf_d = normalized_perf(rho, lam_d, gamma_lin, 0.0, 0.0)
                perf_m = normalized_perf(rho, lam_m, gamma_lin, 0.0, 0.0)
                results[label].append(dict(
                    seed=seed, rho=float(rho), gamma_dB=float(gamma_dB),
                    Rnorm_DRL=perf_d['Rnorm'], Rnorm_MEP=perf_m['Rnorm'],
                    Pe_DRL=perf_d['Pe'], Pe_MEP=perf_m['Pe'],
                    gap=perf_d['Rnorm'] - perf_m['Rnorm'],
                ))
    print(f"seed {seed} done in {time.time()-t0:.1f}s")

json.dump(results, open("heldout_generalization_results.json", "w"), indent=2)

for label in ["in_distribution", "held_out"]:
    gaps = np.array([r['gap'] for r in results[label]])
    pe_d = np.array([r['Pe_DRL'] for r in results[label]])
    pe_m = np.array([r['Pe_MEP'] for r in results[label]])
    print(f"{label:16s} n={len(gaps):3d}  mean(Rnorm_DRL-Rnorm_MEP)={gaps.mean():+.4f} "
          f"std={gaps.std(ddof=1):.4f}  mean Pe_DRL={pe_d.mean():.4f} mean Pe_MEP={pe_m.mean():.4f}")

print("\nSaved heldout_generalization_results.json")
