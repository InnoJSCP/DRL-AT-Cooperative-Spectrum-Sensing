import numpy as np, json, torch, time
from mdp_env import ThresholdEnv
from reinforce_agent import ReinforceAgent
from perf import normalized_perf
from env import N, Pf_of_lambda, Pd_of_lambda
from scipy.stats import ttest_rel, wilcoxon

K = 50
S_DIM = 5
lam_grid = np.linspace(N * 0.95, N * 1.10, K)
gamma_p_lin = 10 ** (-15 / 10.0)

SEEDS = list(range(1, 11))
rho_range = np.arange(0.1, 0.85, 0.05)
snr_range_dB = np.arange(-20, -9, 1.0)


def train_reinforce(seed, episodes=800, ep_len=20, domain_randomize=True, batch_episodes=4):
    env = ThresholdEnv(K=K, seed=seed, domain_randomize=domain_randomize)
    agent = ReinforceAgent(S_DIM, K, seed=seed)
    for ep in range(episodes):
        s = env.reset()
        for t in range(ep_len):
            a = agent.act(s)
            s2, r, done, perf = env.step(a)
            agent.store_reward(r)
            s = s2
        agent.finish_episode(batch_episodes=batch_episodes)
    return agent


def policy(agent, rho_hat, gamma_hat_lin, P_sp_e, P_r_e, Pe_prev=0.25):
    gamma_dB = 10 * np.log10(gamma_hat_lin)
    s = np.array([rho_hat, gamma_dB / 30.0, P_sp_e, P_r_e, Pe_prev], dtype=np.float32)
    a = agent.act_greedy(s)
    return lam_grid[a]


def mep_threshold(rho, gamma_lin):
    Pf = Pf_of_lambda(lam_grid); Pd = Pd_of_lambda(lam_grid, gamma_lin)
    Pe = (1 - rho) * Pf + rho * (1 - Pd)
    return lam_grid[np.argmin(Pe)]


def run():
    results = {'throughput_perfect': [], 'sensing_error': []}
    paired_gaps = {'throughput_perfect': [], 'sensing_error': []}

    print("=== REINFORCE (policy-gradient) baseline, 10 seeds, 2 headline comparisons ===")
    for seed in SEEDS:
        t0 = time.time()
        agent = train_reinforce(seed)

        pg_r, mep_r = [], []
        for rho in rho_range:
            lam_pg = policy(agent, rho, gamma_p_lin, 0.0, 0.0)
            lam_m = mep_threshold(rho, gamma_p_lin)
            pg_r.append(normalized_perf(rho, lam_pg, gamma_p_lin, 0.0, 0.0)['Rnorm'])
            mep_r.append(normalized_perf(rho, lam_m, gamma_p_lin, 0.0, 0.0)['Rnorm'])
        pg_r = np.array(pg_r); mep_r = np.array(mep_r)
        gap = 100 * (pg_r - mep_r) / mep_r
        results['throughput_perfect'].append(float(gap.mean()))
        paired_gaps['throughput_perfect'].extend(gap.tolist())

        pg_pe, mep_pe = [], []
        for gdB in snr_range_dB:
            glin = 10 ** (gdB / 10.0)
            lam_pg = policy(agent, 0.5, glin, 0.0, 0.0)
            lam_m = mep_threshold(0.5, glin)
            pg_pe.append(normalized_perf(0.5, lam_pg, glin, 0.0, 0.0)['Pe'])
            mep_pe.append(normalized_perf(0.5, lam_m, glin, 0.0, 0.0)['Pe'])
        results['sensing_error'].append(float(np.mean(pg_pe) - np.mean(mep_pe)))
        paired_gaps['sensing_error'].extend((np.array(pg_pe) - np.array(mep_pe)).tolist())

        print(f'seed {seed} done in {time.time()-t0:.1f}s: '
              f"thpt_gap={results['throughput_perfect'][-1]:.3f}  pe_gap={results['sensing_error'][-1]:.4f}")

    summary = {}
    for k, v in results.items():
        v = np.array(v)
        n = len(v)
        mean = v.mean(); std = v.std(ddof=1); sem = std / np.sqrt(n)
        tcrit = 2.262  # t_{0.025,9} for n=10, df=9
        ci = (mean - tcrit * sem, mean + tcrit * sem)
        t_stat, p_t = ttest_rel(v, np.zeros(n))
        try:
            w_stat, p_w = wilcoxon(v)
        except ValueError:
            w_stat, p_w = float('nan'), float('nan')
        d = mean / std if std > 0 else float('nan')
        summary[k] = {'per_seed': v.tolist(), 'mean': float(mean), 'std': float(std),
                      'ci95': [float(ci[0]), float(ci[1])], 'cohens_d': float(d),
                      'p_ttest': float(p_t), 'p_wilcoxon': float(p_w)}
        print(f'{k}: mean={mean:.4f} std={std:.4f} 95%CI=[{ci[0]:.4f},{ci[1]:.4f}] '
              f'd={d:.3f} p(t)={p_t:.4f} p(W)={p_w:.4f}')

    json.dump(summary, open('reinforce_results.json', 'w'), indent=2)
    print("DONE")
    return summary


if __name__ == '__main__':
    run()
