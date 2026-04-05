#!/usr/bin/env python3
"""Regenerate supp_fig2_alpha_sweep with only 3 AR models (no ViT/DINOv2)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

alphas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]

# Data from census JSON
phi2 = [1.0, 0.547, 0.413, 0.337, 0.26, 0.204, 0.191]
pythia410m = [1.0, 0.665, 0.499, 0.403, 0.383, 0.299, 0.287]
gpt2 = [1.0, 0.961, 0.93, 0.899, 0.891, 0.848, 0.81]

fig, ax = plt.subplots(figsize=(5.5, 4))

ax.plot(alphas, phi2, 'o-', color='#e74c3c', linewidth=2, markersize=6,
        label='Phi-2 (HG+, R = 0.40)')
ax.plot(alphas, pythia410m, 's-', color='#3498db', linewidth=2, markersize=6,
        label='Pythia-410m (non-HG, R = 0.88)')
ax.plot(alphas, gpt2, '^-', color='#2ecc71', linewidth=2, markersize=6,
        label='GPT-2 (non-HG, R = 1.08)')

ax.axhline(y=0.80, color='grey', linestyle='--', linewidth=1, alpha=0.7)
ax.text(2.02, 0.81, 'HG threshold', fontsize=8, color='grey', va='bottom')

ax.set_xlabel('α (weight on branch: σ₁(I + α · J_branch))', fontsize=10)
ax.set_ylabel('R_ex0', fontsize=10)
ax.set_title('α-sweep: identity moderation of branch hourglass', fontsize=11)
ax.set_xlim(-0.05, 2.15)
ax.set_ylim(0.1, 1.05)
ax.legend(fontsize=9, loc='lower left')
ax.grid(True, alpha=0.3)

plt.tight_layout()

outdir = '/sessions/kind-laughing-newton/mnt/PCI/figures_v7'
fig.savefig(f'{outdir}/supp_fig2_alpha_sweep.png', dpi=200, bbox_inches='tight')
fig.savefig(f'{outdir}/supp_fig2_alpha_sweep.pdf', bbox_inches='tight')
print('Done: supp_fig2_alpha_sweep.png + .pdf')
