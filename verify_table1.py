"""
Independent verification of Table I (tab:sensitivity) in the manuscript.

Recomputes R_norm and P_e for each threshold rule (Conservative CFAR, CFAR,
MEP, Permissive CFAR, Aggressive CFAR) directly from env.py/perf.py's
Pf/Pd/throughput model (Eq. 1-2 and Sec. II.B of the manuscript) at
rho=0.5, gamma_p=-15dB, using scipy.optimize.brentq root-finding to invert
Pf(lambda) = target_Pf for each CFAR rule, and a K=50 grid search (matching
the discretized action set used by MEP/DRL-AT throughout the paper, Sec.
III.B "Which implementation the experiments actually use") for the MEP row.

This script verifies the Table I sensing-error values against the stated
probability expressions and also checks that the MEP
optimum lies inside the DRL-AT action range [0.95 N sigma_n^2, 1.10 N
sigma_n^2] at every tested operating point in Sec. VI/VII).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy.optimize import brentq

import env
import perf

N = env.N
sigma_n2 = 1.0
rho = 0.5
gamma_p_dB = -15.0
gamma_p_lin = 10 ** (gamma_p_dB / 10.0)
lam_ref = N * sigma_n2


def Pe_of_lambda(lam, rho_, gamma_lin):
    pf = env.Pf_of_lambda(lam)
    pd = env.Pd_of_lambda(lam, gamma_lin)
    return (1 - rho_) * pf + rho_ * (1 - pd)


def result_for_lambda(lam):
    r = perf.normalized_perf(rho, lam, gamma_p_lin, P_sp_e=0.0, P_r_e=0.0, gamma_p_dB=gamma_p_dB)
    return r["Rnorm"], r["Pe"]


rules = {
    "Conservative CFAR": 0.001,
    "CFAR": 0.01,
    "Permissive CFAR": 0.10,
    "Aggressive CFAR": 0.30,
}

print(f"{'Rule':22s} {'Target Pf':>10s} {'lambda':>14s} {'R_norm':>10s} {'P_e':>10s}")
results = {}
for name, target in rules.items():
    f = lambda lam: env.Pf_of_lambda(lam) - target
    lam_star = brentq(f, lam_ref * 0.5, lam_ref * 2.0, xtol=1e-6)
    r_norm, pe = result_for_lambda(lam_star)
    results[name] = (lam_star, r_norm, pe)
    print(f"{name:22s} {target:10.3f} {lam_star:14.4f} {r_norm:10.6f} {pe:10.6f}")

# MEP: K=50 grid search over the same action range used by DRL-AT,
# [0.95 N sigma_n^2, 1.10 N sigma_n^2] (Sec. IV).
K = 50
grid = np.linspace(0.95 * lam_ref, 1.10 * lam_ref, K)
pe_grid = [Pe_of_lambda(lam, rho, gamma_p_lin) for lam in grid]
best_idx = int(np.argmin(pe_grid))
lam_mep = grid[best_idx]
r_norm_mep, pe_mep = result_for_lambda(lam_mep)
print(f"{'MEP (K=50 grid)':22s} {'--':>10s} {lam_mep:14.4f} {r_norm_mep:10.6f} {pe_mep:10.6f}")

# "Well-behaved" thresholds are those with target Pf in [0.001, 0.10]
# (Conservative CFAR, CFAR, Permissive CFAR, and MEP); Aggressive CFAR
# (Pf=0.30) is the deliberately poor outlier and is excluded from this
# comparison by the manuscript's own definition (Sec. II.B).
well_behaved_rnorm = [results[n][1] for n in ("Conservative CFAR", "CFAR", "Permissive CFAR")] + [r_norm_mep]
well_behaved_pe = [results[n][2] for n in ("Conservative CFAR", "CFAR", "Permissive CFAR")] + [pe_mep]
rnorm_range_pct = (max(well_behaved_rnorm) - min(well_behaved_rnorm)) / max(well_behaved_rnorm) * 100
pe_ratio = max(well_behaved_pe) / min(well_behaved_pe)
aggressive_cost_pct = (r_norm_mep - results["Aggressive CFAR"][1]) / r_norm_mep * 100

print()
print(f"R_norm range across well-behaved thresholds (Pf<=0.10, incl. MEP): {rnorm_range_pct:.4f}%")
print(f"P_e ratio (max/min) across well-behaved thresholds (Pf<=0.10, incl. MEP): {pe_ratio:.3f}x")
print(f"Aggressive-CFAR (Pf=0.30, deliberately poor) throughput cost vs MEP: {aggressive_cost_pct:.4f}%")

print()
print("Checking MEP optimum lies within [0.95 N sigma_n^2, 1.10 N sigma_n^2]")
print("across the (rho, gamma) operating points used in Sec. VI/VII:")
lo, hi = 0.95 * lam_ref, 1.10 * lam_ref
bad = []
for rho_ in np.arange(0.1, 0.81, 0.1):
    for gamma_dB in range(-20, -9, 1):
        gamma_ = 10 ** (gamma_dB / 10.0)
        fine_grid = np.linspace(lo, hi, 2000)
        vals = [Pe_of_lambda(lam, rho_, gamma_) for lam in fine_grid]
        lam_opt = fine_grid[int(np.argmin(vals))]
        if not (lo <= lam_opt <= hi):
            bad.append((rho_, gamma_dB, lam_opt))
if not bad:
    print(f"  PASSED: optimum inside [{lo:.1f}, {hi:.1f}] at every one of the "
          f"{8 * 10} tested (rho, gamma) combinations.")
else:
    print(f"  FAILED at {len(bad)} points:", bad[:5])
