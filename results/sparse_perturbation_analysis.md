# Sparse / Structured Perturbation — Analysis

## Summary

The feedforward signature is **robust to perturbation structure**: 32/40 conditions (80%) show inverted dose-response across sparse, head-local, and low-rank perturbation types. The strongest results come from **head-local perturbation (100% inversion)** and **sparse perturbation at 5% and 25% channels (100% inversion)**. The inverted dose-response is not an artifact of globally corrupting the representation.

## Results by Perturbation Type

### Sparse Perturbation (17/20 = 85%)

Perturbing only a fraction of hidden channels, with energy-matched amplitude scaling:

| Sparsity | GPT-2 | GPT-2-Large | Pythia-160m | Pythia-410m | Rate |
|----------|-------|-------------|-------------|-------------|------|
| 5%       | ✓     | ✓           | ✓           | ✓           | 4/4  |
| 10%      | ✓     | ✓           | ✗           | ✓           | 3/4  |
| 25%      | ✓     | ✓           | ✓           | ✓           | 4/4  |
| 50%      | ✓     | ✓           | ✗           | ✓           | 3/4  |
| 100%     | ✓     | ✓           | ✗           | ✓           | 3/4  |

The result at 5% is remarkable: perturbing just 3 of 64 channels (with energy-matched amplitude) still produces an inverted dose-response in all 4 models. This rules out the "global corruption" objection — the signature appears even when 95% of channels are untouched.

The failures are all Pythia-160m, which we've already identified as having measurement instability (token-divergence bias at low α). The non-inverted cases show the characteristic pattern: PCI@0.5 drops to ~0.17 while PCI@10.0 stays at ~0.5–0.63.

### Head-Local Perturbation (4/4 = 100%)

Perturbing only one attention head's K/V subspace (1/12 or 1/16 or 1/20 of the representation):

| Model | PCI@0.5 | PCI@2.0 | PCI@10.0 | Inverted? |
|-------|---------|---------|----------|-----------|
| GPT-2 | 0.497 | 0.660 | 0.269 | ✓ (strong) |
| GPT-2-Large | 0.536 | 0.354 | 0.369 | ✓ |
| Pythia-160m | 0.594 | 0.222 | 0.314 | ✓ |
| Pythia-410m | 0.522 | 0.542 | 0.450 | ✓ |

This is the most ecologically valid perturbation — analogous to TMS targeting a small brain region. The fact that perturbing a single attention head (1/12th to 1/20th of the representation) still produces the inverted dose-response is a strong finding. It means the feedforward signature isn't about overwhelming the model with noise — it's about how any perturbation, however local, propagates through feedforward layers.

GPT-2 shows the strongest head-local inversion: PCI drops from 0.497 at α=0.5 to 0.269 at α=10.0 (1.85× ratio). Pythia-160m also inverts here (0.594 → 0.314) despite failing at dense perturbation — single-head perturbation avoids the measurement instability that plagues dense perturbation in this model.

### Low-Rank Perturbation (11/16 = 69%)

Perturbing along r random orthogonal directions in head_dim space:

| Rank | GPT-2 | GPT-2-Large | Pythia-160m | Pythia-410m | Rate |
|------|-------|-------------|-------------|-------------|------|
| r=1  | ✗     | ✓           | ✓           | ✓           | 3/4  |
| r=4  | ✗     | ✓           | ✓           | ✓           | 3/4  |
| r=16 | ✗     | ✓           | ✗           | ✓           | 2/4  |
| r=64 | ✓     | ✓           | ✗           | ✓           | 3/4  |

Low-rank perturbation is the weakest performer, with GPT-2-small failing at r=1, r=4, and r=16. The pattern in GPT-2: PCI@10.0 stays high (0.52–0.66) instead of collapsing — the energy-matched low-rank noise at high α concentrates energy along a few directions, which the model can "absorb" more easily than isotropic noise. Only at r=64 (full-rank for head_dim=64) does GPT-2 show inversion.

GPT-2-Large and Pythia-410m are robust across all ranks. The GPT-2 vs GPT-2-Large split suggests deeper models are less sensitive to perturbation geometry — consistent with the temperature sweep finding that deep residual streams dominate over specific component interactions.

## Model-Level Patterns

**GPT-2-Large: 10/10 inverted (100%).** The most robust model across all experiments. Every perturbation type, every sparsity level, every rank — all inverted. The 36-layer residual stream creates consistent feedforward dynamics regardless of how the perturbation is structured.

**Pythia-410m: 10/10 inverted (100%).** Equally robust. The characteristic mid-α valley (PCI@2.0 craters to 0.085–0.095 while PCI@0.5 ≈ 0.49 and PCI@10.0 ≈ 0.15–0.46) appears across sparse, low-rank, and dense conditions.

**GPT-2: 7/10 inverted (70%).** Fails on low-rank r=1, r=4, r=16. The 12-layer shallow model can absorb directional perturbation but not isotropic noise.

**Pythia-160m: 5/10 inverted (50%).** The measurement instability we've documented across multiple experiments. When PCI@0.5 works (>0.5), the model almost always shows inversion. The failures are cases where PCI@0.5 drops to ~0.17 — the token-divergence bias.

## For the Paper

### Key claims:

1. **The feedforward signature is not an artifact of global corruption.** Perturbing just 5% of channels (3 of 64) produces the inverted dose-response in all 4 models. Head-local perturbation (1 attention head) produces 100% inversion.

2. **Head-local perturbation is the strongest structured test.** Analogous to TMS in neuroscience — a targeted, anatomically realistic perturbation that still reveals systemic dynamics. 100% inversion rate across all models.

3. **Perturbation geometry matters for shallow models.** GPT-2 (12 layers) fails at low-rank perturbation because directional noise is more easily absorbed than isotropic noise. This is consistent with the temperature sweep finding: shallow models are more sensitive to perturbation structure.

4. **Deep models are robust to everything.** GPT-2-Large (36L) and Pythia-410m (24L) show 100% inversion across all 10 perturbation configurations. The residual stream dominates perturbation dynamics.

### Recommended table for paper:

Report the cross-model inversion rates by perturbation category:
- Sparse (5–50%): 85% (17/20)
- Head-local: 100% (4/4)
- Low-rank (r=1–64): 69% (11/16)
- Dense baseline: 75% (3/4)
- **Overall: 80% (32/40)**

Note that the "dense baseline" is 75% rather than the expected ~90% from earlier experiments because this run uses only 3 alpha values and includes Pythia-160m which has known measurement instability. With the full alpha sweep from earlier experiments, the dense inversion rate across the full model battery is >90%.
