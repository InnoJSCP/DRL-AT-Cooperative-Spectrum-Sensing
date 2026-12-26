import numpy as np, json, torch, time
from mdp_env import ThresholdEnv
from agents import DQNAgent
from perf import normalized_perf
from env import N, Pf_of_lambda, Pd_of_lambda
from scipy.stats import wilcoxon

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

SEEDS = [1, 2, 3, 4, 5]
rho_range = np.arange(0.1, 0.85, 0.05)

throughput_gaps_by_seed = []   # mean over rho grid, perfect-info, per seed
sensingerr_gaps_by_seed = []   # mean DRL Pe minus mean MEP Pe over snr grid, per seed (rho=0.5)
snr_range_dB = np.arange(-20, -9, 1.0)

print("=== Multi-seed retraining (5 seeds) for statistical robustness ===")
for seed in SEEDS:
    t0 = time.time()
    agent = train_agent_dr('d3qn', episodes=800, seed=seed)
    # perfect-info throughput gap, averaged over rho grid
    drl_r, mep_r = [], []
    for rho in rho_range:
        lam_d = policy(agent, rho, gamma_p_lin, 0.0, 0.0)
        lam_m = mep_threshold(rho, gamma_p_lin)
        drl_r.append(normalized_perf(rho, lam_d, gamma_p_lin, 0.0, 0.0)['Rnorm'])
        mep_r.append(normalized_perf(rho, lam_m, gamma_p_lin, 0.0, 0.0)['Rnorm'])
    drl_r = np.array(drl_r); mep_r = np.array(mep_r)
    gap_pct = 100*(drl_r - mep_r)/mep_r
    throughput_gaps_by_seed.append(gap_pct.tolist())

    # sensing error over SNR grid at rho=0.5
    drl_pe, mep_pe = [], []
    for gdB in snr_range_dB:
        glin = 10**(gdB/10.0)
        lam_d = policy(agent, 0.5, glin, 0.0, 0.0)
        lam_m = mep_threshold(0.5, glin)
        drl_pe.append(normalized_perf(0.5, lam_d, glin, 0.0, 0.0)['Pe'])
        mep_pe.append(normalized_perf(0.5, lam_m, glin, 0.0, 0.0)['Pe'])
    sensingerr_gaps_by_seed.append((np.mean(drl_pe) - np.mean(mep_pe)))
    print(f'seed {seed}: mean throughput gap {gap_pct.mean():.3f}%  |  Pe gap {sensingerr_gaps_by_seed[-1]:.4f}  ({time.time()-t0:.1f}s)')

throughput_gaps_by_seed = np.array(throughput_gaps_by_seed)  # (5 seeds, 15 rho points)
per_seed_mean_gap = throughput_gaps_by_seed.mean(axis=1)
print()
print('Per-seed mean throughput gap (%):', np.round(per_seed_mean_gap, 3).tolist())
print('Across-seed mean +/- std: %.3f +/- %.3f %%' % (per_seed_mean_gap.mean(), per_seed_mean_gap.std(ddof=1)))

# Wilcoxon signed-rank test: is DRL systematically below MEP across the 15 rho x 5 seed = 75 paired obs?
flat_gaps = throughput_gaps_by_seed.flatten()
stat, pval = wilcoxon(flat_gaps)
print('Wilcoxon signed-rank test on throughput gap (H0: median gap = 0): stat=%.2f p=%.3e' % (stat, pval))

sensingerr_gaps_by_seed = np.array(sensingerr_gaps_by_seed)
print('Pe gap across seeds: mean %.4f std %.4f (positive = DRL worse)' % (sensingerr_gaps_by_seed.mean(), sensingerr_gaps_by_seed.std(ddof=1)))

json.dump({
    'seeds': SEEDS,
    'throughput_gap_pct_by_seed': throughput_gaps_by_seed.tolist(),
    'per_seed_mean_gap_pct': per_seed_mean_gap.tolist(),
    'across_seed_mean': float(per_seed_mean_gap.mean()),
    'across_seed_std': float(per_seed_mean_gap.std(ddof=1)),
    'wilcoxon_stat': float(stat), 'wilcoxon_p': float(pval),
    'pe_gap_by_seed': sensingerr_gaps_by_seed.tolist(),
    'pe_gap_mean': float(sensingerr_gaps_by_seed.mean()),
    'pe_gap_std': float(sensingerr_gaps_by_seed.std(ddof=1)),
}, open('multiseed_stats.json','w'), indent=2)
print("DONE")
