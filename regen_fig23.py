"""Regenerate Fig.2 (convergence) and Fig.3 (sensing error) as 10-seed mean +/-
shaded 95% CI, replacing the single-seed illustrative versions, to visually match the statistical rigor claimed elsewhere in the paper."""
import numpy as np, json, time
from mdp_env import ThresholdEnv
from agents import DQNAgent
from perf import normalized_perf
from env import N, Pf_of_lambda, Pd_of_lambda

K = 50
S_DIM = 5
lam_grid = np.linspace(N * 0.95, N * 1.10, K)
gamma_p_lin = 10 ** (-15 / 10.0)
SEEDS = list(range(1, 11))


def mep_threshold(rho, gamma_lin):
    Pf = Pf_of_lambda(lam_grid); Pd = Pd_of_lambda(lam_grid, gamma_lin)
    Pe = (1 - rho) * Pf + rho * (1 - Pd)
    return lam_grid[np.argmin(Pe)]


def train_and_log(seed, episodes=800, ep_len=20, domain_randomize=True):
    env = ThresholdEnv(K=K, seed=seed, domain_randomize=domain_randomize)
    agent = DQNAgent(S_DIM, K, kind='d3qn', seed=seed)
    ep_rewards = []
    for ep in range(episodes):
        s = env.reset()
        ep_r = 0.0
        for t in range(ep_len):
            a = agent.act(s)
            s2, r, done, perf = env.step(a)
            agent.store(s, a, r, s2)
            agent.learn()
            ep_r += r
            s = s2
        ep_rewards.append(ep_r / ep_len)
    return agent, np.array(ep_rewards)


def sensing_error_sweep(agent, rho=0.3, snr_range_dB=np.arange(-20, 1, 1.0)):
    import torch
    drl_pe, mep_pe = [], []
    for gdB in snr_range_dB:
        glin = 10 ** (gdB / 10.0)
        gamma_dB = 10 * np.log10(glin)
        s = np.array([rho, gamma_dB / 30.0, 0.0, 0.0, 0.25], dtype=np.float32)
        with torch.no_grad():
            q = agent.q(torch.tensor(s, dtype=torch.float32).unsqueeze(0))
            a = int(q.argmax(dim=1).item())
        lam_d = lam_grid[a]
        lam_m = mep_threshold(rho, glin)
        drl_pe.append(normalized_perf(rho, lam_d, glin, 0.0, 0.0)['Pe'])
        mep_pe.append(normalized_perf(rho, lam_m, glin, 0.0, 0.0)['Pe'])
    return np.array(drl_pe), np.array(mep_pe)


if __name__ == '__main__':
    all_conv = []
    all_drl_pe = []
    all_mep_pe = []
    snr_range_dB = np.arange(-20, 1, 1.0)
    for seed in SEEDS:
        t0 = time.time()
        agent, ep_rewards = train_and_log(seed)
        all_conv.append(ep_rewards.tolist())
        drl_pe, mep_pe = sensing_error_sweep(agent)
        all_drl_pe.append(drl_pe.tolist())
        all_mep_pe.append(mep_pe.tolist())
        print(f"seed {seed} done in {time.time()-t0:.1f}s")

    out = {
        'conv_ep_rewards_per_seed': all_conv,  # 10 x 800
        'sensing_snr_dB': snr_range_dB.tolist(),
        'drl_pe_per_seed': all_drl_pe,  # 10 x len(snr_range)
        'mep_pe_per_seed': all_mep_pe,
    }
    json.dump(out, open('fig23_multiseed.json', 'w'))
    print("DONE")
