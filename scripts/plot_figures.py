#!/usr/bin/env python3
"""Regenerate the permutation-null and hyperparameter-sensitivity figures."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)

# Permutation null histogram
res = json.load(open(ROOT / 'cluster' / 'permutation_null_results.json'))
vals = np.array(res['null_mrr'])
obs = res['summary']['observed_mrr']
mean = res['summary']['null_mean']
fig, ax = plt.subplots(figsize=(6.0, 3.6))
ax.hist(vals, bins=40, color='#4C72B0', edgecolor='white', alpha=0.9,
        label='Permutation null (N = 10,000)')
ax.axvline(obs, color='#C44E52', linestyle='--', linewidth=1.8,
           label=f'Observed MRR = {obs:.3f}')
ax.axvline(mean, color='0.35', linestyle=':', linewidth=1.3,
           label=f'Null mean = {mean:.3f}')
ax.set_xlabel('MRR under species-label permutation')
ax.set_ylabel('Frequency')
ax.set_xlim(0.50, 0.82)
ax.legend(frameon=False, fontsize=8, loc='upper left')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(OUT / 'fig_null_mrr.png', dpi=300)
plt.close(fig)

# Hyperparameter validation curves
res = json.load(open(ROOT / 'cluster' / 'hyperparam_sweep_results.json'))
dims = [32, 64, 128, 256]
dvals = [res['by_dim'][str(d)]['validation']['MRR']['mean'] for d in dims]
dsd = [res['by_dim'][str(d)]['validation']['MRR']['sd'] for d in dims]
dt = [res['by_dim'][str(d)]['test']['MRR']['mean'] for d in dims]
epochs = [25, 50, 100, 200]
evals = [res['by_epochs'][str(e)]['validation']['MRR']['mean'] for e in epochs]
esd = [res['by_epochs'][str(e)]['validation']['MRR']['sd'] for e in epochs]
et = [res['by_epochs'][str(e)]['test']['MRR']['mean'] for e in epochs]
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4))
ax = axes[0]
ax.errorbar(dims, dvals, yerr=dsd, marker='o', color='#4C72B0', capsize=3, label='Validation (2022)')
ax.plot(dims, dt, marker='s', linestyle='--', color='#C44E52', label='Test (2023–2024)')
ax.set_xscale('log', base=2); ax.set_xticks(dims); ax.set_xticklabels([str(x) for x in dims])
ax.set_xlabel('Embedding dimension d'); ax.set_ylabel('MRR')
ax.set_title('Dimension sweep (100 epochs, 3 seeds)', fontsize=10)
ax.set_ylim(0.780, 0.840); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=7)
ax = axes[1]
ax.errorbar(epochs, evals, yerr=esd, marker='o', color='#4C72B0', capsize=3, label='Validation (2022)')
ax.plot(epochs, et, marker='s', linestyle='--', color='#C44E52', label='Test (2023–2024)')
ax.set_xticks(epochs); ax.set_xlabel('Training epochs'); ax.set_ylabel('MRR')
ax.set_title('Epoch sweep (d=128, 3 seeds)', fontsize=10)
ax.set_ylim(0.780, 0.840); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=7)
for a in axes:
    a.spines['top'].set_visible(False); a.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(OUT / 'fig_hyperparam_validation.png', dpi=300)
plt.close(fig)
print('wrote figures')
