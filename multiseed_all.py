import numpy as np, json, torch, time
from mdp_env import ThresholdEnv
from agents import DQNAgent
from perf import normalized_perf, majority_rule_QrfQrd, eight_branch_throughput, R_max_reference
from env import N, Pf_of_lambda, Pd_of_lambda, rayleigh_avg_Pd, nakagami_avg_Pd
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

def mep_threshold_fading(rho, fading='rayleigh', m=2, rng_seed=0):
    # kept for reference; actual fig5-consistent evaluation below uses plain mep_threshold()
    # for selection (AWGN-based, matching the canonical pipeline) and fading-averaged Pd for evaluation.
    return mep_threshold(rho, gamma_p_lin)

SEEDS = [6, 7, 8, 9, 10]
rho_range = np.arange(0.1, 0.85, 0.05)
snr_range_dB = np.arange(-20, -9, 1.0)

results = {k: [] for k in ['throughput_perfect', 'sensing_error', 'throughput_imperfect',
                            'throughput_rayleigh', 'throughput_nakagami', 'nonstationary']}
paired_gaps = {k: [] for k in ['throughput_perfect', 'throughput_imperfect',
                                'throughput_rayleigh', 'throughput_nakagami', 'nonstationary',
                                'sensing_error']}

print("=== Comprehensive multi-seed evaluation (5 seeds x 6 headline comparisons) ===")
for seed in SEEDS:
    t0 = time.time()
    agent = train_agent_dr('d3qn', episodes=800, seed=seed)

    # 1. Perfect-info throughput gap
    drl_r, mep_r = [], []
    for rho in rho_range:
        lam_d = policy(agent, rho, gamma_p_lin, 0.0, 0.0)
        lam_m = mep_threshold(rho, gamma_p_lin)
        drl_r.append(normalized_perf(rho, lam_d, gamma_p_lin, 0.0, 0.0)['Rnorm'])
        mep_r.append(normalized_perf(rho, lam_m, gamma_p_lin, 0.0, 0.0)['Rnorm'])
    drl_r=np.array(drl_r); mep_r=np.array(mep_r)
    gap = 100*(drl_r-mep_r)/mep_r
    results['throughput_perfect'].append(float(gap.mean()))
    paired_gaps['throughput_perfect'].extend(gap.tolist())

    # 2. Sensing-error gap at rho=0.5 over SNR sweep
    drl_pe, mep_pe = [], []
    for gdB in snr_range_dB:
        glin = 10**(gdB/10.0)
        lam_d = policy(agent, 0.5, glin, 0.0, 0.0)
        lam_m = mep_threshold(0.5, glin)
        drl_pe.append(normalized_perf(0.5, lam_d, glin, 0.0, 0.0)['Pe'])
        mep_pe.append(normalized_perf(0.5, lam_m, glin, 0.0, 0.0)['Pe'])
    results['sensing_error'].append(float(np.mean(drl_pe) - np.mean(mep_pe)))
    paired_gaps['sensing_error'].extend((np.array(drl_pe)-np.array(mep_pe)).tolist())

    # 3. Imperfect SP/reporting throughput gap (Pe_sp=Pe_r=0.10)
    drl_r2, mep_r2 = [], []
    for rho in rho_range:
        lam_d = policy(agent, rho, gamma_p_lin, 0.10, 0.10)
        lam_m = mep_threshold(rho, gamma_p_lin)  # MEP structurally ignores Pe_sp,Pe_r
        drl_r2.append(normalized_perf(rho, lam_d, gamma_p_lin, 0.10, 0.10)['Rnorm'])
        mep_r2.append(normalized_perf(rho, lam_m, gamma_p_lin, 0.10, 0.10)['Rnorm'])
    drl_r2=np.array(drl_r2); mep_r2=np.array(mep_r2)
    gap2 = 100*(drl_r2-mep_r2)/mep_r2
    results['throughput_imperfect'].append(float(gap2.mean()))
    paired_gaps['throughput_imperfect'].extend(gap2.tolist())

    # 4. Fading (Rayleigh, Nakagami-m) throughput gap, imperfect SP/reporting 0.1/0.1
    # Mirrors run_all3.py's fig5 methodology exactly: MEP threshold selected under the
    # AWGN-based formula (as in the canonical pipeline), both methods evaluated under
    # fading-averaged Pd via majority-rule fusion and the eight-branch throughput model.
    for fad_key, fad_name in [('throughput_rayleigh','rayleigh'), ('throughput_nakagami','nakagami')]:
        drl_r3, mep_r3 = [], []
        for rho in rho_range:
            lam_m = mep_threshold(rho, gamma_p_lin)
            lam_d = policy(agent, rho, gamma_p_lin, 0.10, 0.10)
            if fad_name == 'rayleigh':
                Pd_m = rayleigh_avg_Pd(lam_m, gamma_p_lin); Pd_d = rayleigh_avg_Pd(lam_d, gamma_p_lin)
            else:
                Pd_m = nakagami_avg_Pd(lam_m, gamma_p_lin, m=2); Pd_d = nakagami_avg_Pd(lam_d, gamma_p_lin, m=2)
            Pf_m = Pf_of_lambda(lam_m); Pf_d = Pf_of_lambda(lam_d)
            Qrf_m, Qrd_m = majority_rule_QrfQrd(Pf_m, Pd_m, 0.10)
            Qrf_d, Qrd_d = majority_rule_QrfQrd(Pf_d, Pd_d, 0.10)
            Ravg_m, _, _ = eight_branch_throughput(rho, Qrf_m, Qrd_m, 0.10)
            Ravg_d, _, _ = eight_branch_throughput(rho, Qrf_d, Qrd_d, 0.10)
            Rmax = R_max_reference()
            mep_r3.append(Ravg_m/Rmax); drl_r3.append(Ravg_d/Rmax)
        drl_r3=np.array(drl_r3); mep_r3=np.array(mep_r3)
        gap3 = 100*(drl_r3-mep_r3)/mep_r3
        results[fad_key].append(float(gap3.mean()))
        paired_gaps[fad_key].extend(gap3.tolist())

    # 5. Non-stationary traffic: DRL fast EWMA (alpha=0.05) vs MEP slow EWMA (alpha=0.01)
    rng = np.random.default_rng(100+seed)
    regime_seq = [0.2, 0.5, 0.8, 0.2, 0.5, 0.8]
    period = 150
    ewma_drl, ewma_mep = 0.5, 0.5
    r_drl_ns, r_mep_ns = [], []
    frame = 0
    for regime in regime_seq:
        for _ in range(period):
            H = 1 if rng.random() < regime else 0
            lam_d = policy(agent, ewma_drl, gamma_p_lin, 0.0, 0.0)
            lam_m = mep_threshold(ewma_mep, gamma_p_lin)
            r_drl_ns.append(normalized_perf(regime, lam_d, gamma_p_lin, 0.0, 0.0)['Rnorm'])
            r_mep_ns.append(normalized_perf(regime, lam_m, gamma_p_lin, 0.0, 0.0)['Rnorm'])
            ewma_drl = 0.95*ewma_drl + 0.05*H
            ewma_mep = 0.99*ewma_mep + 0.01*H
            frame += 1
    d_mean = np.mean(r_drl_ns); m_mean = np.mean(r_mep_ns)
    results['nonstationary'].append(float(100*(d_mean-m_mean)/m_mean))
    r_drl_ns=np.array(r_drl_ns); r_mep_ns=np.array(r_mep_ns)
    frame_gap = 100*(r_drl_ns-r_mep_ns)/np.maximum(r_mep_ns,1e-6)
    paired_gaps['nonstationary'].extend(frame_gap.tolist())

    print(f'seed {seed} done in {time.time()-t0:.1f}s: ' +
          ' '.join(f'{k}={results[k][-1]:.3f}' for k in results))

print()
print("=== Summary across 5 seeds (mean +/- std) ===")
summary = {}
for k, v in results.items():
    v = np.array(v)
    summary[k] = {'per_seed': v.tolist(), 'mean': float(v.mean()), 'std': float(v.std(ddof=1))}
    print(f'{k}: {v.mean():.3f} +/- {v.std(ddof=1):.3f}   (per-seed: {np.round(v,3).tolist()})')

# Wilcoxon on throughput_perfect across rho too (already have from before) -- here just report
# a sign-consistency check across all 5 metrics: are all 5 seeds negative (DRL never wins) for each metric?
print()
print("=== Sign consistency (negative = DRL worse in every seed) ===")
for k, v in results.items():
    v = np.array(v)
    print(f'{k}: all negative = {bool(np.all(v<0))}, values = {np.round(v,3).tolist()}')

print()
print("=== Wilcoxon signed-rank tests (paired per-condition gaps, pooled across seeds) ===")
wilcoxon_results = {}
for k, gaps in paired_gaps.items():
    gaps = np.array(gaps)
    try:
        stat, pval = wilcoxon(gaps)
    except ValueError:
        stat, pval = float('nan'), float('nan')
    wilcoxon_results[k] = {'n': len(gaps), 'stat': float(stat), 'p': float(pval)}
    print(f'{k}: n={len(gaps)} stat={stat:.2f} p={pval:.3e}')

summary['wilcoxon'] = wilcoxon_results
json.dump(summary, open('multiseed_all_extra.json','w'), indent=2)
print("DONE")
