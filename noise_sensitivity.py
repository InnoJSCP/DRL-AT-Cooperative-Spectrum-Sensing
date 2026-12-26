"""MEP sensitivity to state-estimation noise: Proposition 1 requires
*unbiased* observation of (rho, gamma); real deployments estimate both with noise
(EWMA lag for rho, energy-based estimation error for gamma). This script quantifies,
first analytically for MEP alone, then empirically against DRL-AT trained under the
identical noisy estimators, how sensing error degrades as that noise grows -- and
whether DRL's learned policy is any more robust to the noise than MEP's direct
plug-in rule is.
"""
import numpy as np, json, time, torch
from env import N, Pf_of_lambda, Pd_of_lambda
from perf import normalized_perf
from mdp_env import ThresholdEnv
from agents import DQNAgent
from scipy.stats import ttest_rel

K = 50
lam_grid = np.linspace(N * 0.95, N * 1.10, K)
rho_true = 0.5
gamma_p_dB_true = -15.0
gamma_p_lin_true = 10 ** (gamma_p_dB_true / 10.0)

# Four noise regimes: (sigma_rho additive on rho_hat, sigma_gamma_dB on gamma_hat)
REGIMES = [
    ('Baseline (paper default)', 0.0, 1.5),
    ('2x', 0.03, 3.0),
    ('4x', 0.06, 6.0),
    ('6x (severe)', 0.10, 9.0),
]


def mep_threshold_from_estimate(rho_hat, gamma_hat_lin):
    Pf = Pf_of_lambda(lam_grid); Pd = Pd_of_lambda(lam_grid, gamma_hat_lin)
    Pe_hat = (1 - rho_hat) * Pf + rho_hat * (1 - Pd)
    return lam_grid[np.argmin(Pe_hat)]


def mep_analytical_sweep(n_mc=3000, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for name, sig_rho, sig_g_dB in REGIMES:
        Pes = []
        for _ in range(n_mc):
            rho_hat = np.clip(rho_true + rng.normal(0, sig_rho), 0.01, 0.99)
            gamma_hat_dB = gamma_p_dB_true + rng.normal(0, sig_g_dB)
            gamma_hat_lin = 10 ** (gamma_hat_dB / 10.0)
            lam = mep_threshold_from_estimate(rho_hat, gamma_hat_lin)
            perf = normalized_perf(rho_true, lam, gamma_p_lin_true, 0.0, 0.0)
            Pes.append(perf['Pe'])
        Pes = np.array(Pes)
        out[name] = {'sigma_rho': sig_rho, 'sigma_gamma_dB': sig_g_dB,
                      'mep_Pe_mean': float(Pes.mean()), 'mep_Pe_std': float(Pes.std(ddof=1))}
        print(f"{name:28s} sigma_rho={sig_rho:.2f} sigma_gamma={sig_g_dB:.1f}dB -> "
              f"MEP Pe = {Pes.mean():.4f} +/- {Pes.std(ddof=1):.4f}")
    return out


class NoisyThresholdEnv(ThresholdEnv):
    """Same training/eval protocol as the paper's ThresholdEnv, but with the SNR and
    traffic-estimator noise levels parameterized so DRL-AT is trained and evaluated
    under the SAME elevated noise regime MEP is being stress-tested against -- both
    methods see identical state-estimation quality at every comparison point."""

    def __init__(self, sigma_rho_extra=0.0, sigma_gamma_extra_dB=0.0, **kwargs):
        super().__init__(**kwargs)
        self.sigma_rho_extra = sigma_rho_extra
        self.sigma_gamma_extra_dB = sigma_gamma_extra_dB

    def _obs(self):
        rho_use = self.rho_est.rho_hat if self.estimate_state else self.rho_true
        if self.sigma_rho_extra > 0:
            rho_use = float(np.clip(rho_use + self.rng.normal(0, self.sigma_rho_extra), 0.01, 0.99))
        gamma_use = self.snr_est.estimate() if self.estimate_state else self.gamma_lin_true
        if self.sigma_gamma_extra_dB > 0:
            gdB = 10 * np.log10(gamma_use) + self.rng.normal(0, self.sigma_gamma_extra_dB)
            gamma_use = 10 ** (gdB / 10.0)
        gamma_use_dB = 10 * np.log10(gamma_use)
        return np.array([rho_use, gamma_use_dB / 30.0, self.P_sp_e, self.P_r_e, self.Pe_prev], dtype=np.float32)


def train_noisy(seed, sigma_rho_extra, sigma_gamma_extra_dB, episodes=800, ep_len=20):
    env = NoisyThresholdEnv(K=K, seed=seed, domain_randomize=True,
                             sigma_rho_extra=sigma_rho_extra, sigma_gamma_extra_dB=sigma_gamma_extra_dB)
    agent = DQNAgent(5, K, kind='d3qn', seed=seed)
    for ep in range(episodes):
        s = env.reset()
        for t in range(ep_len):
            a = agent.act(s)
            s2, r, done, perf = env.step(a)
            agent.store(s, a, r, s2)
            agent.learn()
            s = s2
    return agent


def policy_noisy(agent, rho_hat, gamma_hat_lin, Pe_prev=0.25):
    gamma_dB = 10 * np.log10(gamma_hat_lin)
    s = np.array([rho_hat, gamma_dB / 30.0, 0.0, 0.0, Pe_prev], dtype=np.float32)
    with torch.no_grad():
        q = agent.q(torch.tensor(s, dtype=torch.float32).unsqueeze(0))
        return lam_grid[int(q.argmax(dim=1).item())]


def drl_vs_mep_sweep(seeds=(1, 2, 3), n_mc=1500, episodes=800):
    out = {}
    for name, sig_rho, sig_g_dB in REGIMES:
        gaps = []
        for seed in seeds:
            t0 = time.time()
            agent = train_noisy(seed, sig_rho, sig_g_dB, episodes=episodes)
            rng = np.random.default_rng(1000 + seed)
            drl_pe, mep_pe = [], []
            for _ in range(n_mc):
                rho_hat = np.clip(rho_true + rng.normal(0, sig_rho), 0.01, 0.99)
                gamma_hat_dB = gamma_p_dB_true + rng.normal(0, sig_g_dB)
                gamma_hat_lin = 10 ** (gamma_hat_dB / 10.0)
                lam_d = policy_noisy(agent, rho_hat, gamma_hat_lin)
                lam_m = mep_threshold_from_estimate(rho_hat, gamma_hat_lin)
                drl_pe.append(normalized_perf(rho_true, lam_d, gamma_p_lin_true, 0.0, 0.0)['Pe'])
                mep_pe.append(normalized_perf(rho_true, lam_m, gamma_p_lin_true, 0.0, 0.0)['Pe'])
            gap = float(np.mean(drl_pe) - np.mean(mep_pe))
            gaps.append(gap)
            print(f"  [{name}] seed {seed} trained in {time.time()-t0:.1f}s, Pe gap (DRL-MEP) = {gap:.4f}")
        gaps = np.array(gaps)
        t_stat, p_t = ttest_rel(gaps, np.zeros(len(gaps))) if len(gaps) > 1 else (float('nan'), float('nan'))
        out[name] = {'sigma_rho': sig_rho, 'sigma_gamma_dB': sig_g_dB,
                      'per_seed_gap': gaps.tolist(), 'mean_gap': float(gaps.mean()),
                      'std_gap': float(gaps.std(ddof=1)) if len(gaps) > 1 else 0.0, 'p_ttest': float(p_t)}
    return out


if __name__ == '__main__':
    print("=== MEP-only analytical sensitivity to (rho, gamma) estimation noise ===")
    mep_only = mep_analytical_sweep()
    print()
    print("=== DRL-AT vs MEP sensing-error gap under identical elevated noise (3 seeds) ===")
    drl_vs_mep = drl_vs_mep_sweep()
    for name, _, _ in REGIMES:
        print(f"{name:28s} mean gap={drl_vs_mep[name]['mean_gap']:.4f} "
              f"std={drl_vs_mep[name]['std_gap']:.4f} p={drl_vs_mep[name]['p_ttest']:.4f}")
    json.dump({'mep_only': mep_only, 'drl_vs_mep': drl_vs_mep}, open('noise_sensitivity_results.json', 'w'), indent=2)
    print("DONE")
