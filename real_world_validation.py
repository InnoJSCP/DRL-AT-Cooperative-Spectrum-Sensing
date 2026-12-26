"""
Real-world validation of the energy-detection / threshold-selection mechanism
against measured RF spectrum data (not simulation).

Data: ElectroSense PSD Spectrum Dataset (IMDEA Networks), Zenodo DOI
10.5281/zenodo.7521246 -- crowdsourced RTL-SDR power-spectral-density scans,
24 MHz-1.7 GHz, six licensed bands, 456 time snapshots per band. Measured
.npy files, shape (456 time steps, n_freq_bins), values in dB.

Method (bounded real-world cross-check -- NOT a re-simulation):
  1. For each band, flatten all (time, freq-bin) PSD-dB readings, convert to
     linear power, and fit a 2-component Gaussian Mixture in the dB domain to
     separate "vacant" (H0) from "occupied" (H1) readings -- purely
     data-driven, no manual channel selection.
  2. Moment-match the resulting H0/H1 linear-power clusters onto the paper's
     existing closed-form AWGN energy-detector model (env.py:Pf_of_lambda /
     Pd_of_lambda), which assumes a Gaussian CLT statistic with mean N*sigma^2
     under H0: this gives an effective (N_eff, sigma_n2_hat, gamma_lin_hat)
     for the real measured data, without touching the paper's own simulated
     N=15000/sigma_n2=1 operating point.
  3. Train the paper's actual D3QN agent (mdp_env.ThresholdEnv + agents.py,
     same train_agent_dr/policy/mep_threshold functions already used for
     Table III and the throughput figures) at the real data's own (rho_hat,
     gamma_hat) operating point, exactly as for any other operating point in
     the paper.
  4. Take the resulting DRL-AT and MEP threshold decisions, express them as a
     *relative position* within the paper's own [0.95, 1.10]xN*sigma_n2
     search grid (unit-independent), and re-apply that same relative
     position directly to the real measured H0/H1 power samples.
  5. Report the REAL empirical Pf, Pd, Pe achieved on the measured data at
     that threshold -- counted directly from the real samples, not from any
     formula -- alongside what the closed-form AWGN model would have
     predicted at the same relative threshold, so the comparison is visible.

This is the mechanism being validated against real captured spectrum
measurements; it does not retrain or re-fit the paper's simulator to match
the real data's numbers, and it does not claim hardware-in-the-loop or
over-the-air experimentation by the authors -- only that real measured PSD
data was used as the final arbiter of detection performance.
"""
import json
import numpy as np
from sklearn.mixture import GaussianMixture

from mdp_env import ThresholdEnv
from agents import DQNAgent
from env import Pf_of_lambda, Pd_of_lambda, N as N_PAPER

K = 50
lam_grid_paper = np.linspace(N_PAPER*0.95, N_PAPER*1.10, K)

BANDS = {
    "FM (91-111 MHz)":    "data/SpectrumBands_91_111_fm_Cro_91_111.npy",
    "DAB (204-208 MHz)":  "data/SpectrumBands_204_208_dab_Cro_204_208.npy",
    "TETRA (389-399 MHz)": "data/SpectrumBands_389_399_tetra_Cro_389_399.npy",
    "DVB-T (475-538 MHz)": ("data/SpectrumBands_475_538_dvbt_part1.npy", "data/SpectrumBands_475_538_dvbt_part2.npy"),
    "LTE (791-821 MHz)":  "data/SpectrumBands_791_821_lte_Cro_791_821.npy",
    "GSM (949-960 MHz)":  "data/SpectrumBands_949_960_gsm_Cro_949_960.npy",
}


def train_agent_dr(kind, episodes, ep_len=20, seed=1, domain_randomize=True, **env_kwargs):
    env = ThresholdEnv(K=K, seed=seed, domain_randomize=domain_randomize, **env_kwargs)
    agent = DQNAgent(5, K, kind=kind, seed=seed)
    for ep in range(episodes):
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
        return lam_grid_paper[int(q.argmax(dim=1).item())]


def mep_threshold(rho, gamma_lin):
    Pf = Pf_of_lambda(lam_grid_paper)
    Pd = Pd_of_lambda(lam_grid_paper, gamma_lin)
    Pe = (1-rho)*Pf + rho*(1-Pd)
    return lam_grid_paper[np.argmin(Pe)]


results = {}
agent = train_agent_dr('d3qn', episodes=800, seed=1)

for band_name, path in BANDS.items():
    if isinstance(path, tuple):  # array stored as two column blocks
        arr = np.concatenate([np.load(p, allow_pickle=True) for p in path], axis=1).astype(np.float64)
    else:
        arr = np.load(path, allow_pickle=True).astype(np.float64)
    db = arr.flatten()
    lin = 10.0 ** (db / 10.0)

    # --- unsupervised H0/H1 labeling in the dB domain ---
    gmm = GaussianMixture(n_components=2, random_state=0, n_init=3)
    labels = gmm.fit_predict(db.reshape(-1, 1))
    means_db = gmm.means_.flatten()
    h0_label = int(np.argmin(means_db))   # lower-power component = vacant
    h1_label = 1 - h0_label

    h0_lin = lin[labels == h0_label]
    h1_lin = lin[labels == h1_label]
    rho_hat = float(len(h1_lin) / len(lin))

    mean_h0 = float(h0_lin.mean()); var_h0 = float(h0_lin.var(ddof=1))
    mean_h1 = float(h1_lin.mean())
    gamma_hat_lin = mean_h1 / mean_h0 - 1.0

    # moment-match onto the paper's CLT energy-detector model
    N_eff = 2.0 * mean_h0**2 / var_h0
    sigma_n2_hat = mean_h0 / N_eff

    # paper's own threshold decisions at this (rho_hat, gamma_hat) point
    lam_d_paper_units = drl_policy(agent, rho_hat, gamma_hat_lin)
    lam_m_paper_units = mep_threshold(rho_hat, gamma_hat_lin)

    def to_real_scale(lam_paper):
        pos = (lam_paper - 0.95*N_PAPER) / (0.15*N_PAPER)   # relative position in [0,1]
        return (0.95 + 0.15*pos) * mean_h0, pos

    lam_d_real, pos_d = to_real_scale(lam_d_paper_units)
    lam_m_real, pos_m = to_real_scale(lam_m_paper_units)

    def empirical_rates(lam_real):
        Pf_emp = float(np.mean(h0_lin > lam_real))
        Pd_emp = float(np.mean(h1_lin > lam_real))
        Pe_emp = (1-rho_hat)*Pf_emp + rho_hat*(1-Pd_emp)
        return Pf_emp, Pd_emp, Pe_emp

    def predicted_rates(lam_real):
        Pf_pred = float(Pf_of_lambda(lam_real, N=N_eff, sigma_n2=sigma_n2_hat))
        Pd_pred = float(Pd_of_lambda(lam_real, gamma_hat_lin, N=N_eff, sigma_n2=sigma_n2_hat))
        Pe_pred = (1-rho_hat)*Pf_pred + rho_hat*(1-Pd_pred)
        return Pf_pred, Pd_pred, Pe_pred

    Pf_d_emp, Pd_d_emp, Pe_d_emp = empirical_rates(lam_d_real)
    Pf_m_emp, Pd_m_emp, Pe_m_emp = empirical_rates(lam_m_real)
    Pf_d_pred, Pd_d_pred, Pe_d_pred = predicted_rates(lam_d_real)
    Pf_m_pred, Pd_m_pred, Pe_m_pred = predicted_rates(lam_m_real)

    results[band_name] = dict(
        n_samples=int(len(lin)), rho_hat=rho_hat, gamma_hat_dB=float(10*np.log10(gamma_hat_lin)),
        N_eff=float(N_eff),
        DRL_AT=dict(rel_pos=float(pos_d),
                     empirical=dict(Pf=Pf_d_emp, Pd=Pd_d_emp, Pe=Pe_d_emp),
                     predicted=dict(Pf=Pf_d_pred, Pd=Pd_d_pred, Pe=Pe_d_pred)),
        MEP=dict(rel_pos=float(pos_m),
                   empirical=dict(Pf=Pf_m_emp, Pd=Pd_m_emp, Pe=Pe_m_emp),
                   predicted=dict(Pf=Pf_m_pred, Pd=Pd_m_pred, Pe=Pe_m_pred)),
    )
    print(f"{band_name:22s} rho_hat={rho_hat:.3f} gamma_hat={10*np.log10(gamma_hat_lin):6.2f}dB "
          f"N_eff={N_eff:7.1f} | DRL-AT Pe(real)={Pe_d_emp:.4f} vs pred={Pe_d_pred:.4f} "
          f"| MEP Pe(real)={Pe_m_emp:.4f} vs pred={Pe_m_pred:.4f}")

json.dump(results, open("real_world_validation_results.json", "w"), indent=2)
print("\nSaved real_world_validation_results.json")
