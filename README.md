# Emergent Hourglass Structure in Trained Deep Networks

Code, data, and paper build for Porter (2026), submitted to *Patterns* (Cell Press).

## Repository structure

```
paper/
  build_paper_v35.py          # ReportLab script that generates the manuscript PDF
  hourglass_paper_v35.pdf     # Current compiled manuscript

experiments/
  hourglass_measure.py        # Core sigma_1 profiling via JVP/VJP power iteration
  a0_sigma1_validation_v2.py  # Validation against ground-truth SVD
  a5_float16_eps_sensitivity.py  # Float16 vs float32 measurement artefact
  b1_width_depth_grid.py      # Controlled width x depth factorial grid
  b1_objective_factorial.py   # AR vs MLM objective factorial
  b1_1b_duration_seeds_v3.py  # 1.3B scale duration experiment (3 seeds, 50K steps)
  b2_topology_intervention.py # 6-topology bypass routing intervention
  b3_entropy_manipulation.py  # Entropy manipulation (Markov chains, 5 levels)
  c1_profile_control.py       # Closed-loop spectral regularisation
  d1_census_a100.py           # Cross-architecture survey (A100 batch)
  d1_model_registry.py        # Model registry for survey
  e5_cross_token_decomposition.py  # Self-token vs cross-token Jacobian decomposition
  e9_degradation_hg_positive.py    # Post-hoc degradation experiments
  e10_layer_skip_importance.py     # Layer-skip dispensability (DPPL)
  e15_natural_input_mechanistic.py # Natural-input profiling (ViT, DINOv2, Whisper)
  run_survey.py               # Survey runner
  regen_supp_fig2.py          # Regenerate Supplementary Figure 2
  regen_supp_fig3.py          # Regenerate Supplementary Figure 3

results/
  hourglass_census.json       # Full census data (all 33 models)
  ...                         # Per-experiment result files and JSON outputs

figures/
  fig2_cross_architecture.png # Main text figures
  supp_fig1_branch_profiles.png
  supp_fig2_alpha_sweep.png
  supp_fig3_sublayer.png
  ...                         # All paper figures (PNG + PDF)
```

## Requirements

- Python 3.10+
- PyTorch 2.0+ (float32 inference required for sigma_1 estimation)
- Hugging Face Transformers
- ReportLab (for paper PDF generation)

## Reproducing the paper

```bash
cd paper/
pip install reportlab
python build_paper_v35.py
```

## Key method

Per-layer token-local Jacobian sigma_1 profiling via JVP/VJP power iteration (50 iterations).
R_ex0 = mean(sigma_1 middle third) / mean(sigma_1 edge thirds), excluding layer 0.
R_ex0 < 0.80 = hourglass-positive.

All measurements require float32 inference. Float16 inflates sigma_1 values and destroys the hourglass signal at >= 2.8B scale.
