import numpy as np, json, torch, time
from mdp_env import ThresholdEnv
from agents import DQNAgent
from perf import normalized_perf, eight_branch_throughput, C_rates, majority_rule_QrfQrd, R_max_reference
from env import (N, Pf_of_lambda, Pd_of_lambda, rayleigh_avg_Pd, nakagami_avg_Pd)

np.random.seed(0)
K = 50
S_DIM = 5
lam_grid = np.linspace(N*0.95, N*1.10, K)

def train_agent_dr(kind, episodes, ep_len=20, seed=0, domain_randomize=True, **env_kwargs):
    env = ThresholdEnv(K=K, seed=seed, domain_randomize=domain_randomize, **env_kwargs)
    agent = DQNAgent(S_DIM, K, kind=kind, seed=seed)
    hist = []
    for ep in range(episodes):
        s = env.reset(); ep_r = 0
        for t in range(ep_len):
            a = agent.act(s)
            s2, r, done, perf = env.step(a)
            agent.store(s, a, r, s2)
            agent.learn()
            s = s2
            ep_r += r
        hist.append(ep_r/ep_len)
    return agent, hist

print("=== Retraining D3QN with domain randomization over rho, gamma, P_sp_e, P_r_e ===")
t0=time.time()
d3qn_agent, hist_dr = train_agent_dr('d3qn', episodes=800, seed=1)
print('final avg reward', np.mean(hist_dr[-30:]), 'time', time.time()-t0)
json.dump(hist_dr, open('hist_dr_d3qn.json','w'))

print("=== Retraining DQN (no dueling, ablation) with same domain randomization ===")
dqn_agent, hist_dqn_dr = train_agent_dr('dqn', episodes=800, seed=2)
print('final avg reward', np.mean(hist_dqn_dr[-30:]))
json.dump(hist_dqn_dr, open('hist_dr_dqn.json','w'))

print("=== Convergence comparison (stationary, rho=0.5, non-randomized, matches Fig.2 protocol) ===")
res_conv = {}
for kind in ['d3qn', 'dqn', 'qlearn']:
    _, h = train_agent_dr(kind, episodes=500, seed=10, domain_randomize=False, rho=0.5, P_sp_e=0.0, P_r_e=0.0)
    res_conv[kind] = h
json.dump(res_conv, open('conv2.json','w'))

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

def cfar_threshold(target_Pf=0.10):
    # 0.10 is the conventional CFAR design target referenced in the CR standards
    # literature (e.g. IEEE 802.22 specifies Pf<=0.1); deliberately NOT tuned to
    # this paper's specific (rho,gamma) operating point, unlike MEP/DRL-AT.
    Pf = Pf_of_lambda(lam_grid)
    return lam_grid[np.argmin(np.abs(Pf-target_Pf))]

def heuristic_threshold(gamma_lin, target_Pd=0.90):
    Pd = Pd_of_lambda(lam_grid, gamma_lin)
    return lam_grid[np.argmin(np.abs(Pd-target_Pd))]

CFAR_LAM = cfar_threshold(0.10)
gamma_p_lin = 10**(-15/10.0)

print("=== Fig.3: sensing error vs SNR ===")
snr_range_dB = np.arange(-20, -9, 1.0)
fig3 = {'snr_dB': snr_range_dB.tolist()}
for rho in [0.3, 0.6]:
    pe_mep, pe_drl, pe_cfar, pe_heur = [], [], [], []
    for gdB in snr_range_dB:
        glin = 10**(gdB/10.0)
        lam_m = mep_threshold(rho, glin)
        lam_d = policy(d3qn_agent, rho, glin, 0.0, 0.0)
        pe_mep.append(normalized_perf(rho, lam_m, glin, 0.0, 0.0)['Pe'])
        pe_drl.append(normalized_perf(rho, lam_d, glin, 0.0, 0.0)['Pe'])
        pe_cfar.append(normalized_perf(rho, CFAR_LAM, glin, 0.0, 0.0)['Pe'])
        lam_h = heuristic_threshold(glin)
        pe_heur.append(normalized_perf(rho, lam_h, glin, 0.0, 0.0)['Pe'])
    fig3[f'mep_rho{rho}'] = pe_mep
    fig3[f'drl_rho{rho}'] = pe_drl
    fig3[f'cfar_rho{rho}'] = pe_cfar
    fig3[f'heur_rho{rho}'] = pe_heur
json.dump(fig3, open('fig3_v2.json','w'))

print("=== Fig.4: throughput vs rho, incl new baselines, perfect SP/reporting ===")
rho_range = np.arange(0.1, 0.85, 0.05)
fig4 = {'rho': rho_range.tolist()}
for name in ['drl_at','mep','cfar','heuristic']: fig4[name]=[]
for rho in rho_range:
    lam_d = policy(d3qn_agent, rho, gamma_p_lin, 0.0, 0.0)
    lam_m = mep_threshold(rho, gamma_p_lin)
    lam_h = heuristic_threshold(gamma_p_lin)
    fig4['drl_at'].append(normalized_perf(rho, lam_d, gamma_p_lin, 0.0, 0.0)['Rnorm'])
    fig4['mep'].append(normalized_perf(rho, lam_m, gamma_p_lin, 0.0, 0.0)['Rnorm'])
    fig4['cfar'].append(normalized_perf(rho, CFAR_LAM, gamma_p_lin, 0.0, 0.0)['Rnorm'])
    fig4['heuristic'].append(normalized_perf(rho, lam_h, gamma_p_lin, 0.0, 0.0)['Rnorm'])
json.dump(fig4, open('fig4_v2.json','w'))
print('rho=0.5:', {k: round(v[8],4) for k,v in fig4.items() if k!='rho'})

print("=== Fig.4b: THE KEY TEST - imperfect SP + imperfect reporting (P_sp_e=0.1,P_r_e=0.1) ===")
fig4b = {'rho': rho_range.tolist()}
for name in ['drl_at','mep']: fig4b[name]=[]
Psp, Pre = 0.10, 0.10
for rho in rho_range:
    lam_d = policy(d3qn_agent, rho, gamma_p_lin, Psp, Pre)
    lam_m = mep_threshold(rho, gamma_p_lin)  # MEP formula structurally ignores P_sp_e, P_r_e
    fig4b['drl_at'].append(normalized_perf(rho, lam_d, gamma_p_lin, Psp, Pre)['Rnorm'])
    fig4b['mep'].append(normalized_perf(rho, lam_m, gamma_p_lin, Psp, Pre)['Rnorm'])
json.dump(fig4b, open('fig4b.json','w'))
print('imperfect SP/report, rho=0.5:', {k: round(v[8],4) for k,v in fig4b.items() if k!='rho'})

print("=== Ablations (dueling vs plain DQN; no-SP; no-coop) at perfect SP/report ===")
ablation = {'rho': rho_range.tolist(), 'drl_at': fig4['drl_at'], 'dqn_ablation': [], 'no_sp': [], 'no_coop': []}
for rho in rho_range:
    lam_dqn = policy(dqn_agent, rho, gamma_p_lin, 0.0, 0.0)
    ablation['dqn_ablation'].append(normalized_perf(rho, lam_dqn, gamma_p_lin, 0.0, 0.0)['Rnorm'])
    lam_d = policy(d3qn_agent, rho, gamma_p_lin, 0.0, 0.0)
    ablation['no_sp'].append(normalized_perf(rho, lam_d, gamma_p_lin, 0.5, 0.0)['Rnorm'])
    Pf = Pf_of_lambda(lam_d); Pd = Pd_of_lambda(lam_d, gamma_p_lin)
    Ravg,_,_ = eight_branch_throughput(rho, Pf, Pd, 0.0)  # Mc=1 (no cooperation): raw Pf/Pd, no majority rule
    ablation['no_coop'].append(Ravg/R_max_reference())
json.dump(ablation, open('ablation_v2.json','w'))
print('ablation @rho=0.5:', {k: round(v[8],4) for k,v in ablation.items() if k!='rho'})

print("=== Fig.5: fading channels, imperfect SP/reporting ===")
fig5 = {'rho': rho_range.tolist()}
for fad in ['rayleigh','nakagami']:
    mep_list, drl_list = [], []
    for rho in rho_range:
        lam_m = mep_threshold(rho, gamma_p_lin)
        lam_d = policy(d3qn_agent, rho, gamma_p_lin, 0.1, 0.1)
        if fad=='rayleigh':
            Pd_m = rayleigh_avg_Pd(lam_m, gamma_p_lin); Pd_d = rayleigh_avg_Pd(lam_d, gamma_p_lin)
        else:
            Pd_m = nakagami_avg_Pd(lam_m, gamma_p_lin, m=2); Pd_d = nakagami_avg_Pd(lam_d, gamma_p_lin, m=2)
        Pf_m = Pf_of_lambda(lam_m); Pf_d = Pf_of_lambda(lam_d)
        Qrf_m,Qrd_m = majority_rule_QrfQrd(Pf_m, Pd_m, 0.1)
        Qrf_d,Qrd_d = majority_rule_QrfQrd(Pf_d, Pd_d, 0.1)
        Ravg_m,_,_ = eight_branch_throughput(rho, Qrf_m, Qrd_m, 0.1)
        Ravg_d,_,_ = eight_branch_throughput(rho, Qrf_d, Qrd_d, 0.1)
        Rmax = R_max_reference()
        mep_list.append(Ravg_m/Rmax); drl_list.append(Ravg_d/Rmax)
    fig5[f'mep_{fad}']=mep_list; fig5[f'drl_{fad}']=drl_list
json.dump(fig5, open('fig5_v2.json','w'))
print('fading @rho=0.5:', {k: round(v[8],4) for k,v in fig5.items() if k!='rho'})

print("=== Fig.6: energy efficiency ===")
fig6 = {'rho': rho_range.tolist(), 'drl_at': [], 'mep': []}
for rho in rho_range:
    lam_d = policy(d3qn_agent, rho, gamma_p_lin, 0.0, 0.0)
    lam_m = mep_threshold(rho, gamma_p_lin)
    fig6['drl_at'].append(normalized_perf(rho, lam_d, gamma_p_lin, 0.0, 0.0)['EE'])
    fig6['mep'].append(normalized_perf(rho, lam_m, gamma_p_lin, 0.0, 0.0)['EE'])
json.dump(fig6, open('fig6_v2.json','w'))

print("=== Non-stationary traffic: DRL vs MEP-with-lagged-rho-estimate ===")
from env import TrafficProcess, TrafficEstimator
rng = np.random.default_rng(99)
traffic = TrafficProcess(mode='nonstationary', regimes=[0.2,0.5,0.8], switch_period=150, rng=rng)
rho_est_fast = TrafficEstimator(alpha=0.05)   # DRL's online estimator
rho_est_slow = TrafficEstimator(alpha=0.01)   # MEP deployment: infrequently-recomputed threshold (realistic op. constraint)
drl_curve, mep_curve = [], []
for t in range(900):
    H, rho_true = traffic.step()
    rho_est_fast.update(H); rho_est_slow.update(H)
    lam_d = policy(d3qn_agent, rho_est_fast.rho_hat, gamma_p_lin, 0.0, 0.0)
    lam_m = mep_threshold(rho_est_slow.rho_hat, gamma_p_lin)
    drl_curve.append(normalized_perf(rho_true, lam_d, gamma_p_lin, 0.0, 0.0)['Rnorm'])
    mep_curve.append(normalized_perf(rho_true, lam_m, gamma_p_lin, 0.0, 0.0)['Rnorm'])
drl_curve=np.array(drl_curve); mep_curve=np.array(mep_curve)
json.dump({'drl': drl_curve.tolist(), 'mep': mep_curve.tolist()}, open('nonstationary_v2.json','w'))
print('overall mean Rnorm: DRL %.4f  MEP(lagged) %.4f  (%.2f%% rel. gain)' % (
    drl_curve.mean(), mep_curve.mean(), 100*(drl_curve.mean()-mep_curve.mean())/mep_curve.mean()))
# transient window right after each switch
for sp in [150,300,450,600,750]:
    d = drl_curve[sp:sp+30].mean(); m = mep_curve[sp:sp+30].mean()
    print(f'  post-switch@{sp}: DRL {d:.4f} MEP {m:.4f} gain {100*(d-m)/m:.2f}%')

print("=== Estimation-noise robustness ===")
_, hist_perfect = train_agent_dr('d3qn', episodes=1, seed=4, domain_randomize=False, rho=0.5, P_sp_e=0.0, P_r_e=0.0)  # placeholder unused
robust = {}
for label, gamma_hat, rho_hat in [('perfect', gamma_p_lin, 0.5), ('noisy_rho', gamma_p_lin, 0.5+0.08), ('noisy_snr', gamma_p_lin*10**(2/10.0), 0.5)]:
    lam_d = policy(d3qn_agent, rho_hat, gamma_hat, 0.0, 0.0)
    perf = normalized_perf(0.5, lam_d, gamma_p_lin, 0.0, 0.0)  # evaluated at TRUE rho=0.5,gamma
    robust[label] = perf['Rnorm']
print(robust)
json.dump(robust, open('robust_v2.json','w'))

print("ALL DONE v3")
