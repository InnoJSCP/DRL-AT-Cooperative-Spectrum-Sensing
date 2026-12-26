"""Regenerate Fig.2 (convergence) and Fig.3 (sensing error) as 10-seed mean +/- 95% CI."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("fig23_multiseed.json") as f:
    d = json.load(f)

# ---------- Fig 2: convergence, mean +/- 95% CI across 10 seeds ----------
rewards = np.array(d["conv_ep_rewards_per_seed"])  # (10, 800)

# 15-episode moving average per seed, then aggregate across seeds
def moving_avg(x, w=15):
    c = np.cumsum(np.insert(x, 0, 0))
    ma = (c[w:] - c[:-w]) / w
    # pad front with expanding-window average so length matches
    head = np.array([x[:i+1].mean() for i in range(w-1)])
    return np.concatenate([head, ma])

ma_per_seed = np.array([moving_avg(rewards[s]) for s in range(rewards.shape[0])])
mean_curve = ma_per_seed.mean(axis=0)
std_curve = ma_per_seed.std(axis=0, ddof=1)
n = ma_per_seed.shape[0]
tcrit = 2.262  # t(0.975, df=9)
ci_half = tcrit * std_curve / np.sqrt(n)
episodes = np.arange(1, rewards.shape[1] + 1)

plt.figure(figsize=(5.0, 3.6))
plt.plot(episodes, mean_curve, color="#1f4e8c", lw=1.6, label="D3QN (10-seed mean)")
plt.fill_between(episodes, mean_curve - ci_half, mean_curve + ci_half,
                  color="#1f4e8c", alpha=0.22, label="95% CI")
plt.xlabel("Training episode")
plt.ylabel("Mean reward (15-ep. moving avg.)")
plt.title("Training convergence, 10-seed mean $\\pm$ 95% CI")
plt.legend(loc="lower right", fontsize=8)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("fig2_convergence_multiseed.png", dpi=220)
plt.close()
print("Saved fig2_convergence_multiseed.png")

# ---------- Fig 3: sensing error vs SNR, mean +/- 95% CI across 10 seeds ----------
snr = np.array(d["sensing_snr_dB"])
drl_pe = np.array(d["drl_pe_per_seed"])  # (10, 21)
mep_pe = np.array(d["mep_pe_per_seed"])  # (10, 21)

drl_mean = drl_pe.mean(axis=0)
drl_std = drl_pe.std(axis=0, ddof=1)
mep_mean = mep_pe.mean(axis=0)
mep_std = mep_pe.std(axis=0, ddof=1)
n2 = drl_pe.shape[0]
ci_drl = tcrit * drl_std / np.sqrt(n2)
ci_mep = tcrit * mep_std / np.sqrt(n2)

plt.figure(figsize=(5.0, 3.6))
plt.plot(snr, mep_mean, color="#b3261e", lw=1.8, marker="o", ms=3, label="MEP (10-seed mean)")
plt.fill_between(snr, mep_mean - ci_mep, mep_mean + ci_mep, color="#b3261e", alpha=0.18)
plt.plot(snr, drl_mean, color="#1f4e8c", lw=1.8, marker="s", ms=3, label="DRL-AT (10-seed mean)")
plt.fill_between(snr, drl_mean - ci_drl, drl_mean + ci_drl, color="#1f4e8c", alpha=0.18)
plt.xlabel("SNR (dB)")
plt.ylabel("Sensing error $P_e$")
plt.title("Sensing error vs. SNR, $\\rho=0.3$, 10-seed mean $\\pm$ 95% CI")
plt.legend(loc="upper right", fontsize=8)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("fig3_sensing_error_multiseed.png", dpi=220)
plt.close()
print("Saved fig3_sensing_error_multiseed.png")

# quick numeric summary for the caption/text
print("Convergence: final-100-episode mean reward across seeds:",
      round(float(rewards[:, -100:].mean()), 4),
      "+/-", round(float(rewards[:, -100:].mean(axis=1).std(ddof=1)), 4))
print("Sensing error at lowest SNR point:", snr[0],
      "DRL mean", round(float(drl_mean[0]), 4), "MEP mean", round(float(mep_mean[0]), 4))
print("Sensing error at highest SNR point:", snr[-1],
      "DRL mean", round(float(drl_mean[-1]), 4), "MEP mean", round(float(mep_mean[-1]), 4))
