import numpy as np, json, time
from mdp_env import ThresholdEnv
from agents import DQNAgent
from perf import normalized_perf
from env import N, rayleigh_avg_Pd, nakagami_avg_Pd, Pf_of_lambda

np.random.seed(0)
K = 50
S_DIM = 5

def train_agent(kind, episodes=500, ep_len=20, traffic_kwargs=None, seed=0):
    traffic_kwargs = traffic_kwargs or {}
    env = ThresholdEnv(K=K, seed=seed, **traffic_kwargs)
    agent = DQNAgent(S_DIM, K, kind=kind, seed=seed)
    rewards_hist = []
    for ep in range(episodes):
        s = env.reset()
        ep_r = 0
        for t in range(ep_len):
            a = agent.act(s)
            s2, r, done, perf = env.step(a)
            agent.store(s, a, r, s2)
            agent.learn()
            s = s2
            ep_r += r
        rewards_hist.append(ep_r/ep_len)
    return agent, rewards_hist

print("=== Experiment 1: convergence (stationary, rho=0.5) ===")
t0=time.time()
results_conv = {}
for kind in ['d3qn', 'dqn', 'qlearn']:
    agent, hist = train_agent(kind, episodes=500, ep_len=20,
                               traffic_kwargs=dict(P_sp_e=0.0, P_r_e=0.0, rho=0.5))
    results_conv[kind] = hist
    print(kind, 'final avg reward', np.mean(hist[-20:]))
print('time', time.time()-t0)
json.dump(results_conv, open('conv.json','w'))

# convergence episode (first episode where smoothed reward >= 95% of final plateau)
def conv_episode(hist, window=20, frac=0.95):
    hist = np.array(hist)
    smooth = np.convolve(hist, np.ones(window)/window, mode='valid')
    plateau = np.mean(hist[-window:])
    thresh = frac*plateau
    idx = np.argmax(smooth >= thresh)
    return idx+window

conv_eps = {k: int(conv_episode(v)) for k,v in results_conv.items()}
print('convergence episodes:', conv_eps)
json.dump(conv_eps, open('conv_eps.json','w'))
