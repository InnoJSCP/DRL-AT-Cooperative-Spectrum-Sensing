# Code and data for "DRL-AT: Adaptive Sensing Threshold for Cooperative Spectrum Sensing"

Supplementary code and data accompanying the manuscript (TCCN-TP-26-1248).

## Requirements
Python 3.10+, numpy, scipy, torch, matplotlib. Run scripts from this folder (`python script.py`).

## Core modules
- `env.py`, `mdp_env.py` - cooperative sensing environment / MDP
- `agents.py` - D3QN, DQN and baseline agents
- `perf.py` - analytic throughput and error model (majority-rule fusion)

## Reproducing the paper's results
| Paper item | Script | Output |
|---|---|---|
| Table 1 (MEP thresholds) | `verify_table1.py` | console |
| Convergence, sensing-error, throughput, fading, energy, non-stationary figures | `run_all.py`, `run_all2.py`, `run_all3.py`, `make_figs.py`, `make_fig23.py`, `regen_fig23.py`, `regen_fig_throughput.py` | `fig*.json`, `fig*.png` |
| Multi-seed statistics and raw seeds | `multiseed_all.py`, `multiseed_study.py` | `multiseed_*.json`, `seedlevel_stats*.json`, `rawseeds_table.csv` |
| Ablations, expanded baselines | `expanded_baselines.py` | `ablation*.json`, `expanded_*.json` |
| Policy-gradient (REINFORCE) comparison | `reinforce_agent.py`, `reinforce_eval.py` | `reinforce_results.json` |
| Noise sensitivity | `noise_sensitivity.py` | `noise_sensitivity_results.json` |
| Recurrent / higher-order / Markov probes | `recurrent_probe.py`, `higher_order_probe.py`, `markov_probe.py` | `recurrent_probe_results.json`, `markov_probe.json` |
| Held-out generalization | `heldout_generalization.py` | `heldout_generalization_results.json` |
| Real measured-spectrum validation | `real_world_validation.py` | `real_world_validation_results.json` |

## Data
`data/` holds the six measured spectrum recordings (FM, DAB, TETRA, DVB-T, LTE, GSM; `.npy`, 456 time steps x frequency bins, dB) read by `real_world_validation.py` (the DVB-T recording is stored as two column blocks, `..._part1.npy` and `..._part2.npy`, joined along the frequency axis when loaded). Running that script reproduces `real_world_validation_results.json` exactly.

Source: ElectroSense PSD Spectrum Dataset (IMDEA Networks Institute), Zenodo, doi:10.5281/zenodo.7521246 - https://zenodo.org/records/7521246 (archive: https://zenodo.org/records/7521246/files/spectrum_bands.tar.gz).
