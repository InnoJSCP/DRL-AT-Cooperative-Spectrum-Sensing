import numpy as np, torch, torch.nn as nn, json, time
from mdp_env import ThresholdEnv
from agents import DQNAgent
from perf import reward
from env import N

K = 50
S_DIM = 5
lam_grid = np.linspace(N*0.95, N*1.10, K)

def train_dqn_variant(kind, episodes=800, ep_len=20, seed=0):
    env = ThresholdEnv(K=K, seed=seed, domain_randomize=True)
    agent = DQNAgent(S_DIM, K, kind=kind, seed=seed)
    hist = []
    for ep in range(episodes):
        s = env.reset()
        ep_r = 0.0
        for t in range(ep_len):
            a = agent.act(s)
            s2, r, done, perf = env.step(a)
            agent.store(s, a, r, s2)
            agent.learn()
            s = s2
            ep_r += r
        hist.append(ep_r/ep_len)
    return agent, hist

# ---------------- Supervised regression baseline ----------------
# A network trained with full supervision on the reward-maximizing action for each
# sampled state (computed by brute-force grid search over the *true* reward), i.e. an
# oracle-labeled classifier. This tests whether the RL formulation itself (trial-and-error
# credit assignment) is the bottleneck, independent of function-approximation capacity.
class SupervisedNet(nn.Module):
    def __init__(self, s_dim, K, hidden=(128,64)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(s_dim, hidden[0]), nn.ReLU(),
                                  nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
                                  nn.Linear(hidden[1], K))
    def forward(self, x):
        return self.net(x)

def best_action_label(rho_true, gamma_lin_true, gamma_p_dB, P_sp_e, P_r_e):
    """Brute-force oracle: which of the K actions maximizes the *true* reward for this state."""
    best_a, best_r = 0, -1e9
    for a in range(K):
        lam = lam_grid[a]
        r, _ = reward(rho_true, lam, gamma_lin_true, P_sp_e, P_r_e, gamma_p_dB=gamma_p_dB)
        if r > best_r:
            best_r = r; best_a = a
    return best_a

def train_supervised(episodes=800, ep_len=20, seed=0):
    """Same domain-randomized state distribution as RL training, but each transition is an
    (observed state, oracle-best-action) supervised pair -- trained with cross-entropy loss
    rather than TD learning."""
    torch.manual_seed(seed); np.random.seed(seed)
    env = ThresholdEnv(K=K, seed=seed, domain_randomize=True)
    net = SupervisedNet(S_DIM, K)
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    hist = []
    for ep in range(episodes):
        s = env.reset()
        ep_r = 0.0
        for t in range(ep_len):
            label = best_action_label(env.rho_true, env.gamma_lin_true, env.gamma_p_dB, env.P_sp_e, env.P_r_e)
            logits = net(torch.tensor(s, dtype=torch.float32).unsqueeze(0))
            loss = nn.functional.cross_entropy(logits, torch.tensor([label]))
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                a = int(net(torch.tensor(s, dtype=torch.float32).unsqueeze(0)).argmax(dim=1).item())
            lam = lam_grid[a]
            r, perf = reward(env.rho_true, lam, env.gamma_lin_true, env.P_sp_e, env.P_r_e, gamma_p_dB=env.gamma_p_dB)
            env.Pe_prev = perf['Pe']
            H, rho_now = env.traffic.step(); env.rho_true = rho_now; env.rho_est.update(H)
            s = env._obs()
            ep_r += r
        hist.append(ep_r/ep_len)
    return net, hist

def policy_of(agent_or_net, is_supervised, rho_hat, gamma_hat_lin, P_sp_e, P_r_e, Pe_prev=0.25):
    gamma_dB = 10*np.log10(gamma_hat_lin)
    s = torch.tensor([rho_hat, gamma_dB/30.0, P_sp_e, P_r_e, Pe_prev], dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        if is_supervised:
            q = agent_or_net(s)
        else:
            q = agent_or_net.q(s)
        return lam_grid[int(q.argmax(dim=1).item())]

if __name__ == '__main__':
    SEEDS = [1,2,3,4,5]
    variants = ['d3qn', 'dueling_only', 'double_only', 'dqn']
    results = {v: [] for v in variants}
    results['supervised'] = []
    results['qlearn'] = []

    print("=== Expanded baseline comparison: separating dueling vs double-Q contributions ===")
    for seed in SEEDS:
        for v in variants:
            t0=time.time()
            agent, hist = train_dqn_variant(v, seed=seed)
            final_reward = float(np.mean(hist[-30:]))
            results[v].append(final_reward)
            print(f'seed {seed} {v}: final_reward={final_reward:.4f} ({time.time()-t0:.1f}s)')
        t0=time.time()
        _, hist_q = train_dqn_variant('qlearn', seed=seed)
        results['qlearn'].append(float(np.mean(hist_q[-30:])))
        print(f'seed {seed} qlearn: final_reward={results["qlearn"][-1]:.4f} ({time.time()-t0:.1f}s)')
        t0=time.time()
        net, hist_s = train_supervised(seed=seed)
        results['supervised'].append(float(np.mean(hist_s[-30:])))
        print(f'seed {seed} supervised: final_reward={results["supervised"][-1]:.4f} ({time.time()-t0:.1f}s)')

    print()
    print("=== Summary (mean +/- std over 5 seeds) ===")
    summary = {}
    for k, v in results.items():
        v = np.array(v)
        summary[k] = {'per_seed': v.tolist(), 'mean': float(v.mean()), 'std': float(v.std(ddof=1))}
        print(f'{k}: {v.mean():.4f} +/- {v.std(ddof=1):.4f}')

    json.dump(summary, open('expanded_baselines.json','w'), indent=2)
    print("DONE")
