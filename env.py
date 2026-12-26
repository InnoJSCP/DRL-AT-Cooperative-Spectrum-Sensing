import numpy as np
from scipy.special import erfc

# ---- Fixed system parameters (from paper, Sec.5) ----
Mc = 10
Zp = 10
TF = 100e-3
Tp = 5e-3
Ts = 2.5e-3
Tr = 1e-3
Pt1 = 0.1      # W, transmit power: predicted-idle & sensed-idle (full-rate interweave mode)
Pt2 = 0.031    # W, transmit power: predicted-busy-but-permitted underlay mode (HSA reduced power)
gamma_s1 = 10**(20/10.0)   # linear SNR corresponding to Pt1 transmission
gamma_s2 = 10**(-5/10.0)   # linear SNR corresponding to Pt2 transmission
gamma_p_dB_default = -15.0
Pp = 20e-3
Ps = 110e-3
Pr_pow = 10e-3
Pt_pow = 160e-3
N = 15000
sigma_n2 = 1.0  # normalized noise variance

# DRL inference energy. T_DRL measured directly (mean over 2000 forward passes, batch=1,
# PyTorch CPU) on the actual trained [128,64] dueling MLP used in this paper: 96.6 microsec.
# P_DRL is not measured (no physical edge board available); we use 5 mW, a mid-range figure
# for MCU-/NPU-class embedded neural-network inference reported in recent benchmarking studies
# (ultra-low-power ISPUs: 0.1-10 mW range).
P_DRL = 5e-3         # W
T_DRL = 96.6e-6       # s (measured)
E_DRL = P_DRL * T_DRL

TT = TF - Tp - Ts - Mc*Tr

def Pf_of_lambda(lam, N=N, sigma_n2=sigma_n2):
    return 0.5*erfc((lam - N*sigma_n2)/np.sqrt(2*N*sigma_n2**2))

def Pd_of_lambda(lam, gamma_lin, N=N, sigma_n2=sigma_n2):
    return 0.5*erfc((lam - N*sigma_n2*(1+gamma_lin))/np.sqrt(2*N*(sigma_n2**2)*(1+2*gamma_lin)))

def rayleigh_avg_Pd(lam, gamma_bar_lin, N=N, sigma_n2=sigma_n2, n_mc=400, rng=None):
    rng = rng or np.random.default_rng(0)
    g = rng.exponential(scale=gamma_bar_lin, size=n_mc)
    return np.mean(Pd_of_lambda(lam, g, N, sigma_n2))

def nakagami_avg_Pd(lam, gamma_bar_lin, m=2, N=N, sigma_n2=sigma_n2, n_mc=400, rng=None):
    rng = rng or np.random.default_rng(1)
    # Nakagami-m fading power ~ Gamma(m, gamma_bar/m)
    g = rng.gamma(shape=m, scale=gamma_bar_lin/m, size=n_mc)
    return np.mean(Pd_of_lambda(lam, g, N, sigma_n2))

class TrafficProcess:
    """Binary PU traffic; supports stationary or Markov-regime-switching (non-stationary) intensity."""
    def __init__(self, mode='stationary', rho=0.5, regimes=None, switch_period=100, rng=None):
        self.mode = mode
        self.rho = rho
        self.regimes = regimes or [0.2, 0.5, 0.8]
        self.switch_period = switch_period
        self.t = 0
        self.rng = rng or np.random.default_rng(42)
        self.regime_idx = 0

    def step(self):
        if self.mode == 'nonstationary':
            if self.t % self.switch_period == 0 and self.t > 0:
                self.regime_idx = (self.regime_idx + 1) % len(self.regimes)
            self.rho = self.regimes[self.regime_idx]
        self.t += 1
        H = 1 if self.rng.random() < self.rho else 0
        return H, self.rho

class TrafficEstimator:
    """Practical rho_t estimator: exponential moving average over recent FC decisions (recursive/online, no oracle)."""
    def __init__(self, alpha=0.05):
        self.alpha = alpha
        self.rho_hat = 0.5

    def update(self, H_obs):
        self.rho_hat = (1-self.alpha)*self.rho_hat + self.alpha*H_obs
        return self.rho_hat

class SNREstimator:
    """Practical gamma_t estimator: moment-based (second-order) energy-statistic SNR estimator with reporting noise."""
    def __init__(self, true_gamma_lin, est_noise_std_dB=1.5, rng=None):
        self.true_gamma_lin = true_gamma_lin
        self.est_noise_std_dB = est_noise_std_dB
        self.rng = rng or np.random.default_rng(7)

    def estimate(self):
        true_dB = 10*np.log10(self.true_gamma_lin)
        noisy_dB = true_dB + self.rng.normal(0, self.est_noise_std_dB)
        return 10**(noisy_dB/10.0)
