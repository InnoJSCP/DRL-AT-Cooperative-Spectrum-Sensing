import numpy as np, json
import torch
from mdp_env import ThresholdEnv
from agents import DQNAgent
from perf import normalized_perf
from env import (N, Pf_of_lambda, Pd_of_lambda, rayleigh_avg_Pd, nakagami_avg_Pd,
                  TrafficEstimator, SNREstimator)
from run_all import train_agent, K, S_DIM

np.random.seed(0)
lam_grid = np.linspace(N*0.85, N*1.20, K)

# ---------- Train the main D3QN policy (stationary AWGN, perfect-report reference) ----------
print("Training main D3QN policy...")
d3qn_agent, _ = train_agent('d3qn', episodes=400, ep_len=20,
                             traffic_kwargs=dict(P_sp_e=0.0, P_r_e=0.0, rho=0.5), seed=1)

def d3qn_policy(rho_hat, gamma_hat_lin, P_sp_e, P_r_e, Pe_prev=0.25, agent=d3qn_agent):
    gamma_dB = 10*np.log10(gamma_hat_lin)
    s = np.array([rho_hat, gamma_dB/30.0, P_sp_e, P_r_e, Pe_prev], dtype=np.float32)
    with torch.no_grad():
        q = agent.q(torch.tensor(s).unsqueeze(0))
        a = int(q.argmax(dim=1).item())
    return lam_grid[a]

def mep_threshold(rho, gamma_lin, P_sp_e=0.0, P_r_e=0.0, gamma_p_dB=-15.0):
    """Analytical MEP baseline: threshold minimizing closed-form Pe=(1-rho)Pf+rho*Pm over the domain."""
    Pf = Pf_of_lambda(lam_grid)
    Pd = Pd_of_lambda(lam_grid, gamma_lin)
    Pe = (1-rho)*Pf + rho*(1-Pd)
    return lam_grid[np.argmin(Pe)]

def cfar_threshold(target_Pf=0.1):
    """Fixed threshold baseline constant Pf regardless of rho, gamma."""
    Pf = Pf_of_lambda(lam_grid)
    return lam_grid[np.argmin(np.abs(Pf-target_Pf))]

def heuristic_threshold(gamma_lin):
    """SNR-only adaptive heuristic ignores traffic intensity rho."""
    Pd = Pd_of_lambda(lam_grid, gamma_lin)
    return lam_grid[np.argmin(np.abs(Pd-0.9))]

CFAR_LAM = cfar_threshold(0.1)

# ---------- Fig.3 style: sensing error vs SNR ----------
print("Sensing error vs SNR...")
snr_range_dB = np.arange(-20, -9, 1.0)
fig3 = {'snr_dB': snr_range_dB.tolist()}
for rho in [0.3, 0.6]:
    pe_mep, pe_drl = [], []
    for gdB in snr_range_dB:
        glin = 10**(gdB/10.0)
        lam_m = mep_threshold(rho, glin)
        lam_d = d3qn_policy(rho, glin, 0.0, 0.0)
        pe_mep.append(normalized_perf(rho, lam_m, glin, 0.0, 0.0)['Pe'])
        pe_drl.append(normalized_perf(rho, lam_d, glin, 0.0, 0.0)['Pe'])
    fig3[f'mep_rho{rho}'] = pe_mep
    fig3[f'drl_rho{rho}'] = pe_drl
json.dump(fig3, open('fig3.json','w'))

# ---------- Fig.4 style: throughput vs traffic intensity, incl. NEW baselines ----------
print("Throughput vs traffic intensity (with new baselines)...")
rho_range = np.arange(0.1, 0.85, 0.05)
gamma_p_lin = 10**(-15/10.0)
fig4 = {'rho': rho_range.tolist()}
series_names = ['drl_at', 'mep', 'cfar', 'heuristic']
for name in series_names: fig4[name] = []
for rho in rho_range:
    lam_d = d3qn_policy(rho, gamma_p_lin, 0.0, 0.0)
    lam_m = mep_threshold(rho, gamma_p_lin)
    lam_h = heuristic_threshold(gamma_p_lin)
    fig4['drl_at'].append(normalized_perf(rho, lam_d, gamma_p_lin, 0.0, 0.0)['Rnorm'])
    fig4['mep'].append(normalized_perf(rho, lam_m, gamma_p_lin, 0.0, 0.0)['Rnorm'])
    fig4['cfar'].append(normalized_perf(rho, CFAR_LAM, gamma_p_lin, 0.0, 0.0)['Rnorm'])
    fig4['heuristic'].append(normalized_perf(rho, lam_h, gamma_p_lin, 0.0, 0.0)['Rnorm'])
json.dump(fig4, open('fig4.json','w'))
print('At rho=0.5: DRL-AT %.4f MEP %.4f CFAR %.4f Heuristic %.4f' % (
    fig4['drl_at'][8], fig4['mep'][8], fig4['cfar'][8], fig4['heuristic'][8]))

# ---------- Ablations: no dueling (DQN), no-SP, no-coop(Mc=1) ----------
print("Ablations...")
dqn_agent, _ = train_agent('dqn', episodes=400, ep_len=20,
                            traffic_kwargs=dict(P_sp_e=0.0, P_r_e=0.0, rho=0.5), seed=2)
def dqn_policy(rho_hat, gamma_hat_lin, P_sp_e, P_r_e, Pe_prev=0.25, agent=dqn_agent):
    gamma_dB = 10*np.log10(gamma_hat_lin)
    s = np.array([rho_hat, gamma_dB/30.0, P_sp_e, P_r_e, Pe_prev], dtype=np.float32)
    with torch.no_grad():
        q = agent.q(torch.tensor(s).unsqueeze(0))
        a = int(q.argmax(dim=1).item())
    return lam_grid[a]

from perf import eight_branch_throughput, C_rates, majority_rule_QrfQrd, R_max_reference
def rnorm_no_coop(rho, lam, gamma_lin, P_sp_e, P_r_e, gamma_p_dB=-15.0):
    # single-CU (no cooperation): Mc=1, majority rule degenerates to single detector
    Pf = Pf_of_lambda(lam); Pd = Pd_of_lambda(lam, gamma_lin)
    Prf = (1-Pf)*P_r_e + Pf*(1-P_r_e)
    Prd = (1-Pd)*P_r_e + Pd*(1-P_r_e)
    Ravg, p, Ck = eight_branch_throughput(rho, Prf, Prd, P_sp_e, gamma_p_dB)
    return Ravg/R_max_reference()

def rnorm_no_sp(rho, lam, gamma_lin, P_r_e, gamma_p_dB=-15.0):
    # spectrum prediction disabled -> effectively P_sp_e = 0.5 (uninformative prediction)
    return normalized_perf(rho, lam, gamma_lin, 0.5, P_r_e, gamma_p_dB)['Rnorm']

ablation = {'rho': rho_range.tolist(), 'drl_at': fig4['drl_at'], 'dqn_ablation': [], 'no_sp': [], 'no_coop': []}
for rho in rho_range:
    lam_dqn = dqn_policy(rho, gamma_p_lin, 0.0, 0.0)
    ablation['dqn_ablation'].append(normalized_perf(rho, lam_dqn, gamma_p_lin, 0.0, 0.0)['Rnorm'])
    lam_d = d3qn_policy(rho, gamma_p_lin, 0.0, 0.0)
    ablation['no_sp'].append(rnorm_no_sp(rho, lam_d, gamma_p_lin, 0.0))
    ablation['no_coop'].append(rnorm_no_coop(rho, lam_d, gamma_p_lin, 0.0, 0.0))
json.dump(ablation, open('ablation.json','w'))

# ---------- Fading channels (Fig.5 style) ----------
print("Fading channels...")
fig5 = {'rho': rho_range.tolist()}
for fad in ['rayleigh', 'nakagami']:
    mep_list, drl_list = [], []
    for rho in rho_range:
        P_sp_e, P_r_e = 0.1, 0.1
        lam_m = mep_threshold(rho, gamma_p_lin, P_sp_e, P_r_e)
        lam_d = d3qn_policy(rho, gamma_p_lin, P_sp_e, P_r_e)
        if fad == 'rayleigh':
            Pd_m = rayleigh_avg_Pd(lam_m, gamma_p_lin); Pd_d = rayleigh_avg_Pd(lam_d, gamma_p_lin)
        else:
            Pd_m = nakagami_avg_Pd(lam_m, gamma_p_lin, m=2); Pd_d = nakagami_avg_Pd(lam_d, gamma_p_lin, m=2)
        Pf_m = Pf_of_lambda(lam_m); Pf_d = Pf_of_lambda(lam_d)
        Prf_m,_ = (1-Pf_m)*P_r_e+Pf_m*(1-P_r_e), None
        Qrf_m, Qrd_m = majority_rule_QrfQrd(Pf_m, Pd_m, P_r_e)
        Qrf_d, Qrd_d = majority_rule_QrfQrd(Pf_d, Pd_d, P_r_e)
        Ravg_m,_,_ = eight_branch_throughput(rho, Qrf_m, Qrd_m, P_sp_e)
        Ravg_d,_,_ = eight_branch_throughput(rho, Qrf_d, Qrd_d, P_sp_e)
        Rmax = R_max_reference()
        mep_list.append(Ravg_m/Rmax); drl_list.append(Ravg_d/Rmax)
    fig5[f'mep_{fad}'] = mep_list
    fig5[f'drl_{fad}'] = drl_list
json.dump(fig5, open('fig5.json','w'))

# ---------- Energy efficiency (Fig.6 style) ----------
print("Energy efficiency...")
fig6 = {'rho': rho_range.tolist(), 'drl_at': [], 'mep': []}
for rho in rho_range:
    lam_d = d3qn_policy(rho, gamma_p_lin, 0.0, 0.0)
    lam_m = mep_threshold(rho, gamma_p_lin)
    fig6['drl_at'].append(normalized_perf(rho, lam_d, gamma_p_lin, 0.0, 0.0)['EE'])
    fig6['mep'].append(normalized_perf(rho, lam_m, gamma_p_lin, 0.0, 0.0)['EE'])
json.dump(fig6, open('fig6.json','w'))

# ---------- NEW: Non-stationary traffic adaptability ----------
print("Non-stationary traffic test...")
_, hist_ns_d3qn = train_agent('d3qn', episodes=900, ep_len=20,
    traffic_kwargs=dict(P_sp_e=0.0, P_r_e=0.0, traffic_mode='nonstationary',
                         regimes=[0.2,0.5,0.8], switch_period=150), seed=3)
_, hist_ns_mep_equiv = [], []
json.dump({'hist': hist_ns_d3qn}, open('nonstationary.json','w'))
# re-convergence time after each regime switch
hist = np.array(hist_ns_d3qn)
switch_points = [150,300,450,600,750]
recon_times = []
for sp in switch_points:
    if sp+40 > len(hist): continue
    pre = np.mean(hist[sp-10:sp])
    seg = hist[sp:sp+60]
    target = 0.95*np.mean(hist[sp+40:sp+60])
    idx = np.argmax(seg >= target)
    recon_times.append(int(idx))
print('re-convergence episodes after switch:', recon_times)
json.dump({'recon_times': recon_times}, open('recon_times.json','w'))

# ---------- NEW: perfect vs estimated state robustness ----------
print("Estimation robustness...")
agent_perfect, hist_perfect = train_agent('d3qn', episodes=400, ep_len=20,
    traffic_kwargs=dict(P_sp_e=0.0, P_r_e=0.0, rho=0.5, estimate_state=False), seed=4)
agent_est, hist_est = train_agent('d3qn', episodes=400, ep_len=20,
    traffic_kwargs=dict(P_sp_e=0.0, P_r_e=0.0, rho=0.5, estimate_state=True), seed=5)
robust = {'perfect_final': float(np.mean(hist_perfect[-20:])), 'estimated_final': float(np.mean(hist_est[-20:]))}
print(robust)
json.dump(robust, open('robust.json','w'))

print("ALL DONE")
