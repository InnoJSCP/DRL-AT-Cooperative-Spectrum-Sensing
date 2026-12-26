import json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 10, 'figure.dpi': 600, 'savefig.dpi': 600, 'font.family': 'serif'})

# ---- Fig 2: convergence ----
conv = json.load(open('conv2.json'))
plt.figure(figsize=(5,3.6))
labels = {'d3qn':'D3QN (proposed)', 'dqn':'DQN (no dueling, ablation)', 'qlearn':'Tabular Q-learning (binned)'}
for k in ['d3qn','dqn','qlearn']:
    v = np.array(conv[k])
    w = np.convolve(v, np.ones(15)/15, mode='valid')
    plt.plot(w, label=labels[k])
plt.xlabel('Training episode'); plt.ylabel('Average reward (15-ep moving avg)')
plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('fig2_convergence.png'); plt.close()

# ---- Fig 3: sensing error vs SNR ----
f3 = json.load(open('fig3_v2.json'))
plt.figure(figsize=(5.4,3.8))
snr = f3['snr_dB']
plt.plot(snr, f3['mep_rho0.3'], 'b-s', ms=3, label='MEP, $\\rho$=0.3')
plt.plot(snr, f3['drl_rho0.3'], 'b--o', ms=3, label='DRL-AT, $\\rho$=0.3')
plt.plot(snr, f3['cfar_rho0.3'], 'g-.^', ms=3, lw=1, label='Fixed CFAR ($P_f$=0.10), $\\rho$=0.3')
plt.plot(snr, f3['heur_rho0.3'], 'm:d', ms=3, lw=1, label='SNR-heuristic ($P_d$=0.90), $\\rho$=0.3')
plt.xlabel('SNR $\\gamma_p$ (dB)'); plt.ylabel('Sensing error probability $P_e$')
plt.legend(fontsize=7); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('fig3_sensing_error.png'); plt.close()

# ---- Fig 4: throughput vs rho (perfect info) ----
f4 = json.load(open('fig4_v2.json'))
plt.figure(figsize=(5,3.6))
rho = f4['rho']
plt.plot(rho, f4['mep'], 'b-s', ms=3, label='MEP (analytical)')
plt.plot(rho, f4['drl_at'], 'r--o', ms=3, label='DRL-AT (proposed)')
plt.plot(rho, f4['cfar'], 'g-.^', ms=3, label='Fixed CFAR')
plt.plot(rho, f4['heuristic'], 'm:d', ms=3, label='SNR-heuristic')
plt.xlabel('Traffic intensity $\\rho$'); plt.ylabel('Normalized throughput $R_{norm}$')
plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('fig4_throughput.png'); plt.close()

# ---- Fig 4b: imperfect SP/reporting ----
f4b = json.load(open('fig4b.json'))
plt.figure(figsize=(5,3.6))
plt.plot(f4b['rho'], f4b['mep'], 'b-s', ms=3, label='MEP (analytical)')
plt.plot(f4b['rho'], f4b['drl_at'], 'r--o', ms=3, label='DRL-AT (proposed)')
plt.xlabel('Traffic intensity $\\rho$'); plt.ylabel('Normalized throughput $R_{norm}$')
plt.title('$P_e^{sp}=0.10,\\ P_e^{r}=0.10$', fontsize=9)
plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('fig4b_imperfect.png'); plt.close()

# ---- Fig 5: fading ----
f5 = json.load(open('fig5_v2.json'))
plt.figure(figsize=(5,3.6))
plt.plot(f5['rho'], f5['mep_rayleigh'], 'b-s', ms=3, label='MEP, Rayleigh')
plt.plot(f5['rho'], f5['drl_rayleigh'], 'b--o', ms=3, label='DRL-AT, Rayleigh')
plt.plot(f5['rho'], f5['mep_nakagami'], 'r-s', ms=3, label='MEP, Nakagami-$m$')
plt.plot(f5['rho'], f5['drl_nakagami'], 'r--o', ms=3, label='DRL-AT, Nakagami-$m$')
plt.xlabel('Traffic intensity $\\rho$'); plt.ylabel('Normalized throughput $R_{norm}$')
plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('fig5_fading.png'); plt.close()

# ---- Fig 6: energy efficiency ----
f6 = json.load(open('fig6_v2.json'))
plt.figure(figsize=(5,3.6))
plt.plot(f6['rho'], f6['mep'], 'b-s', ms=3, label='MEP (analytical)')
plt.plot(f6['rho'], f6['drl_at'], 'r--o', ms=3, label='DRL-AT (proposed)')
plt.xlabel('Traffic intensity $\\rho$'); plt.ylabel('Energy efficiency (bits/Joule)')
plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('fig6_energy.png'); plt.close()

# ---- Fig 7: non-stationary traffic trace ----
ns = json.load(open('nonstationary_v2.json'))
drl = np.array(ns['drl']); mep = np.array(ns['mep'])
plt.figure(figsize=(5.2,3.6))
t = np.arange(len(drl))
plt.plot(t, mep, 'b-', lw=0.8, label='MEP (lagged $\\hat\\rho$, $\\alpha$=0.01)')
plt.plot(t, drl, 'r-', lw=0.8, alpha=0.8, label='DRL-AT (fast $\\hat\\rho$, $\\alpha$=0.05)')
for sp in [150,300,450,600,750]:
    plt.axvline(sp, color='gray', ls=':', lw=0.7)
plt.xlabel('Frame index'); plt.ylabel('Normalized throughput $R_{norm}$')
plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('fig7_nonstationary.png'); plt.close()

# ---- Fig 8: ablation ----
ab = json.load(open('ablation_v2.json'))
plt.figure(figsize=(5,3.6))
plt.plot(ab['rho'], ab['drl_at'], 'k-o', ms=3, label='DRL-AT-HSA-SPC (full)')
plt.plot(ab['rho'], ab['dqn_ablation'], 'c--v', ms=3, label='DQN (no dueling)')
plt.plot(ab['rho'], ab['no_sp'], 'm-.^', ms=3, label='No spectrum prediction')
plt.plot(ab['rho'], ab['no_coop'], 'g:d', ms=3, label='No cooperation ($M_c$=1)')
plt.xlabel('Traffic intensity $\\rho$'); plt.ylabel('Normalized throughput $R_{norm}$')
plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('fig_ablation.png'); plt.close()

print("all figures regenerated")
