#!/usr/bin/env python3
"""Regenerate supp_fig3_sublayer with only 3 AR decoder panels (no ViT/DINOv2)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Data from census JSON
models = {
    'Phi-2 (HG+, 32L)': {
        'attn': [50.3, 2.2, 1.98, 2.16, 2.05, 1.59, 2.01, 2.27, 2.01, 1.57, 1.93, 2.08, 2.12, 1.84, 1.94, 1.7, 1.72, 1.83, 1.88, 1.77, 1.55, 1.59, 1.51, 1.51, 1.61, 1.57, 1.61, 1.52, 2.14, 2.09, 2.05, 1.83],
        'mlp':  [97.9, 3.82, 3.24, 3.75, 3.72, 3.3, 3.31, 3.25, 3.02, 2.88, 2.76, 2.47, 2.44, 2.36, 2.29, 2.12, 2.13, 2.02, 2.01, 2.15, 2.0, 2.15, 2.12, 2.1, 2.1, 2.13, 2.15, 2.36, 2.77, 3.27, 3.2, 4.87],
        'full': [106.51, 4.1, 3.62, 4.02, 4.1, 3.48, 3.64, 3.73, 3.48, 3.25, 3.2, 3.07, 3.05, 2.91, 2.92, 2.55, 2.71, 2.54, 2.59, 2.72, 2.48, 2.68, 2.64, 2.62, 2.76, 2.69, 2.66, 2.92, 4.23, 4.2, 4.15, 5.31],
    },
    'Pythia-410m (non-HG, 24L)': {
        'attn': [28.93, 3.56, 1.56, 2.54, 1.64, 2.18, 2.92, 4.07, 4.34, 2.72, 3.18, 4.29, 2.56, 2.48, 2.13, 2.14, 3.52, 2.36, 2.22, 2.38, 5.72, 3.87, 1.8, 1.67],
        'mlp':  [52.62, 3.43, 3.73, 3.23, 3.22, 2.88, 2.92, 2.51, 2.56, 2.4, 2.27, 2.21, 2.29, 3.01, 2.33, 2.4, 2.67, 3.11, 2.71, 3.36, 2.99, 3.33, 3.47, 4.88],
        'full': [53.21, 4.42, 3.86, 3.47, 3.36, 2.9, 3.66, 4.31, 4.63, 3.2, 3.47, 4.51, 3.02, 3.73, 2.91, 2.87, 4.52, 3.63, 3.43, 4.59, 6.63, 5.52, 3.78, 5.05],
    },
    'GPT-2 (non-HG, 12L)': {
        'attn': [22.41, 3.71, 6.42, 5.63, 3.96, 4.35, 3.78, 4.92, 4.53, 5.03, 4.75, 9.05],
        'mlp':  [27.05, 3.56, 4.45, 4.79, 4.24, 4.33, 3.94, 3.74, 3.22, 3.39, 6.07, 7.66],
        'full': [34.46, 3.45, 8.71, 7.47, 5.01, 5.36, 4.68, 5.6, 5.11, 5.25, 6.27, 9.27],
    },
}

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for idx, (name, d) in enumerate(models.items()):
    ax = axes[idx]
    n = len(d['attn'])
    layers = list(range(n))

    # Skip layer 0 in plot (embedding singularity)
    plot_layers = layers[1:]
    attn_plot = d['attn'][1:]
    mlp_plot = d['mlp'][1:]
    full_plot = d['full'][1:]

    ax.plot(plot_layers, attn_plot, 'o-', color='#3498db', linewidth=1.5,
            markersize=3, label='Attention')
    ax.plot(plot_layers, mlp_plot, 's-', color='#e74c3c', linewidth=1.5,
            markersize=3, label='MLP')
    ax.plot(plot_layers, full_plot, '--', color='#888888', linewidth=1,
            label='Full layer')

    letter = chr(ord('a') + idx)
    ax.set_title(f'{letter}  {name}', fontsize=10, fontweight='bold')
    ax.set_xlabel('Layer', fontsize=9)
    if idx == 0:
        ax.set_ylabel('σ₁', fontsize=10)
    ax.legend(fontsize=7, loc='upper left')
    ax.grid(True, alpha=0.3)

fig.suptitle('Sublayer σ₁ decomposition: attention vs MLP per layer',
             fontsize=12, fontweight='bold', y=1.02)

plt.tight_layout()

outdir = '/sessions/kind-laughing-newton/mnt/PCI/figures_v7'
fig.savefig(f'{outdir}/supp_fig3_sublayer.png', dpi=200, bbox_inches='tight')
fig.savefig(f'{outdir}/supp_fig3_sublayer.pdf', bbox_inches='tight')
print('Done: supp_fig3_sublayer.png + .pdf')
