import numpy as np
from env import (Mc, TT, TF, gamma_s1, gamma_s2, gamma_p_dB_default,
                  Pf_of_lambda, Pd_of_lambda, Pp, Ps, Pr_pow, Pt_pow, E_DRL)

def majority_rule_QrfQrd(Pf, Pd, Pre, Mc=Mc):
    # reporting-channel-degraded per-CU probabilities (Eqs 8-9), homogeneous CUs
    Prf = (1-Pf)*Pre + Pf*(1-Pre)
    Prd = (1-Pd)*Pre + Pd*(1-Pre)
    kk = Mc//2 + 1
    l = np.arange(kk, Mc+1)
    from scipy.special import comb
    Qrf = np.sum(comb(Mc, l)*(Prf**l)*((1-Pf)**(Mc-l)))
    Qrd = np.sum(comb(Mc, l)*(Prd**l)*((1-Pd)**(Mc-l)))
    return np.clip(Qrf, 0, 1), np.clip(Qrd, 0, 1)

def C_rates(gamma_p_lin):
    C0 = TT/TF*np.log2(1+gamma_s1)
    C1 = TT/TF*np.log2(1+gamma_s1/(1+gamma_p_lin))
    C2 = TT/TF*np.log2(1+gamma_s2)
    C3 = TT/TF*np.log2(1+gamma_s2/(1+gamma_p_lin))
    return C0, C1, C2, C3

def eight_branch_throughput(rho, Qrf, Qrd, P_sp_e, gamma_p_dB=gamma_p_dB_default):
    """8-branch average throughput (Eq.16 structure): H x SP x FC.
    Pt1 (full power) used iff SP=idle & FC=idle; else Pt2 (underlay)."""
    gamma_p_lin = 10**(gamma_p_dB/10.0)
    C0, C1, C2, C3 = C_rates(gamma_p_lin)
    P_H0, P_H1 = 1-rho, rho
    P_SPidle_H0, P_SPbusy_H0 = 1-P_sp_e, P_sp_e
    P_SPidle_H1, P_SPbusy_H1 = P_sp_e, 1-P_sp_e
    P_FCidle_H0, P_FCbusy_H0 = 1-Qrf, Qrf
    P_FCidle_H1, P_FCbusy_H1 = 1-Qrd, Qrd

    branches = []
    for H, PH, P_SPidle, P_SPbusy, P_FCidle, P_FCbusy, C_pt1, C_pt2 in [
        (0, P_H0, P_SPidle_H0, P_SPbusy_H0, P_FCidle_H0, P_FCbusy_H0, C0, C2),
        (1, P_H1, P_SPidle_H1, P_SPbusy_H1, P_FCidle_H1, P_FCbusy_H1, C1, C3),
    ]:
        # SP=idle, FC=idle -> Pt1
        branches.append((PH*P_SPidle*P_FCidle, C_pt1))
        # SP=idle, FC=busy -> Pt2
        branches.append((PH*P_SPidle*P_FCbusy, C_pt2))
        # SP=busy, FC=idle -> Pt2 (SP overrides: underlay regardless of hypothetical FC outcome)
        branches.append((PH*P_SPbusy*P_FCidle, C_pt2))
        # SP=busy, FC=busy -> Pt2
        branches.append((PH*P_SPbusy*P_FCbusy, C_pt2))
    p = np.array([b[0] for b in branches])
    Ck = np.array([b[1] for b in branches])
    assert abs(p.sum()-1.0) < 1e-6
    Ravg = np.sum(p*Ck)
    return Ravg, p, Ck

def energy_total(p, Pt_pow=Pt_pow):
    # p indices: [H0-Pt1full, H0-Pt2, H0-Pt2, H0-Pt2, H1-Pt1full, H1-Pt2,H1-Pt2,H1-Pt2]
    # simplified single sensing+reporting+prediction energy per frame + inference energy
    E1 = Pp*0.005 + Ps*0.0025 + Pr_pow*Mc*0.001  # prediction+sensing+reporting energy (Ws)
    E2 = E1  # identical overhead regardless of branch (transmit energy handled separately/omitted, consistent w/ paper's EE definition focus on sensing/pred/report+DRL overhead)
    Etot = E1 + E2 + E_DRL
    return Etot

def R_max_reference():
    C0, C1, C2, C3 = C_rates(10**(gamma_p_dB_default/10.0))
    return C0  # best-case clean full-power rate, used to normalize

def normalized_perf(rho, lam, gamma_lin, P_sp_e, P_r_e, gamma_p_dB=gamma_p_dB_default):
    Pf = Pf_of_lambda(lam)
    Pd = Pd_of_lambda(lam, gamma_lin)
    Qrf, Qrd = majority_rule_QrfQrd(Pf, Pd, P_r_e)
    Ravg, p, Ck = eight_branch_throughput(rho, Qrf, Qrd, P_sp_e, gamma_p_dB)
    Rmax = R_max_reference()
    Rnorm = Ravg/Rmax
    Etot = energy_total(p)
    EE = Ravg/Etot
    Pe = (1-rho)*Pf + rho*(1-Pd)
    Pm = 1-Pd
    return dict(Rnorm=Rnorm, EE=EE, Pe=Pe, Pf=Pf, Pd=Pd, Pm=Pm, Qrf=Qrf, Qrd=Qrd)

def reward(rho, lam, gamma_lin, P_sp_e, P_r_e, alpha=1.0, beta=0.5, eta=6.0, Pth_m=0.1, gamma_p_dB=gamma_p_dB_default):
    # v2: continuous miss-detection-excess penalty (replaces original binary indicator).
    # The binary form gave zero gradient signal once Pm exceeded Pth_m, so at low SNR
    # (where Pm>Pth_m is unavoidable for any threshold) the agent received no protection
    # pressure at all and collapsed onto a throughput-only policy. The continuous excess
    # term keeps pushing the agent toward lower Pm even in that regime.
    perf = normalized_perf(rho, lam, gamma_lin, P_sp_e, P_r_e, gamma_p_dB)
    excess = max(0.0, perf['Pm'] - Pth_m)
    r = alpha*perf['Rnorm'] - beta*perf['Pe'] - eta*excess
    return r, perf
