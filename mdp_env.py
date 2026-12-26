import numpy as np
from env import N, TrafficProcess, TrafficEstimator, SNREstimator
from perf import reward

class ThresholdEnv:
    def __init__(self, K=50, P_sp_e=0.0, P_r_e=0.0, gamma_p_dB=-15.0,
                 traffic_mode='stationary', rho=0.5, regimes=None, switch_period=100,
                 estimate_state=True, seed=0, domain_randomize=False,
                 rho_range=(0.1, 0.8), gamma_range_dB=(-20, -10),
                 spe_range=(0.0, 0.15), pre_range=(0.0, 0.15)):
        self.K = K
        self.lam_grid = np.linspace(N*0.95, N*1.10, K)  # narrowed to the operative transition region
        self.P_sp_e = P_sp_e
        self.P_r_e = P_r_e
        self.gamma_p_dB = gamma_p_dB
        self.gamma_lin_true = 10**(gamma_p_dB/10.0)
        self.rng = np.random.default_rng(seed)
        self.traffic = TrafficProcess(mode=traffic_mode, rho=rho, regimes=regimes,
                                       switch_period=switch_period, rng=self.rng)
        self.rho_est = TrafficEstimator(alpha=0.05)
        self.snr_est = SNREstimator(self.gamma_lin_true, est_noise_std_dB=1.5, rng=self.rng)
        self.estimate_state = estimate_state
        self.Pe_prev = 0.25
        self.rho_true = rho
        self.domain_randomize = domain_randomize
        self.rho_range = rho_range
        self.gamma_range_dB = gamma_range_dB
        self.spe_range = spe_range
        self.pre_range = pre_range

    def _obs(self):
        rho_use = self.rho_est.rho_hat if self.estimate_state else self.rho_true
        gamma_use = self.snr_est.estimate() if self.estimate_state else self.gamma_lin_true
        gamma_use_dB = 10*np.log10(gamma_use)
        return np.array([rho_use, gamma_use_dB/30.0, self.P_sp_e, self.P_r_e, self.Pe_prev], dtype=np.float32)

    def reset(self):
        self.Pe_prev = 0.25
        if self.domain_randomize:
            rho0 = self.rng.uniform(*self.rho_range)
            self.traffic.rho = rho0
            self.rho_true = rho0
            self.rho_est.rho_hat = rho0 + self.rng.normal(0, 0.05)
            self.gamma_p_dB = self.rng.uniform(*self.gamma_range_dB)
            self.gamma_lin_true = 10**(self.gamma_p_dB/10.0)
            self.snr_est.true_gamma_lin = self.gamma_lin_true
            self.P_sp_e = self.rng.uniform(*self.spe_range)
            self.P_r_e = self.rng.uniform(*self.pre_range)
        return self._obs()

    def step(self, action_idx):
        lam = self.lam_grid[action_idx]
        r, perf = reward(self.rho_true, lam, self.gamma_lin_true, self.P_sp_e, self.P_r_e,
                          gamma_p_dB=self.gamma_p_dB)
        self.Pe_prev = perf['Pe']
        # advance traffic
        H, rho_now = self.traffic.step()
        self.rho_true = rho_now
        self.rho_est.update(H)
        obs = self._obs()
        return obs, r, False, perf
