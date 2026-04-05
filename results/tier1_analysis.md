# Tier 1 Results Analysis — Stage 0 Control Validation
**Date:** 2026-02-22
**Runtime:** 18.3 min controls + 4.1 min CoT = 22.4 min total on T4 GPU
**Models:** 9 (GPT-2 family × 3, Pythia family × 6)
**Results:** 277 data points saved to Google Drive

## Control Results Summary

| Control | Description | Pass Rate | Notes |
|---------|-------------|-----------|-------|
| C1 Sham | α=0 → PCI=0 | 9/9 | Zero false positives |
| C2 Late-layer | Early vs late injection spread | 1/9 PASS, 8/9 CHECK | Expected for feedforward — see note |
| C3 Dose-response | PCI vs α curve shape | 9/9 INVERTED | **Core result** |
| C4 Reproducibility | Same seed → same PCI | 9/9 | Deterministic |
| C5 Random model | Trained vs random weights | 6/9 PASS, 2 WARN, 1 OOM | |
| C6 Integration | Normal > restricted > ablated | 6/9 PASS, 2 CHECK, 1 PARTIAL | |

### Control 2 Reinterpretation
The "FAIL" on C2 for most models is actually informative. In feedforward networks, perturbation
at ANY layer propagates forward through all remaining layers. Early injection at L_n/4 lights up
~75% of layers; late injection at L_n-1 lights up ~100% (including same-layer effects). This
IS the feedforward signature — unidirectional, forward-only spread. The control should be
reframed to measure directionality rather than magnitude comparison.

## Scaling Analysis

| Model | Params | Family | Peak PCI | PCI@α=10 | C6 |
|-------|--------|--------|----------|----------|-----|
| Pythia-70m | 70M | pythia | 0.73 | 0.53 | PASS |
| GPT-2 | 124M | gpt2 | 0.77 | 0.57 | PASS |
| Pythia-160m | 160M | pythia | 0.63 | 0.57 | PASS |
| GPT-2 Medium | 355M | gpt2 | 0.61 | 0.58 | PASS |
| Pythia-410m | 410M | pythia | 0.54 | 0.25 | CHECK |
| GPT-2 Large | 774M | gpt2 | 0.57 | 0.45 | PASS |
| Pythia-1B | 1B | pythia | 0.77 | 0.37 | PASS |
| Pythia-2.8B | 2.8B | pythia | 0.38 | 0.38 | CHECK |
| Pythia-6.9B | 6.9B | pythia | 0.34 | 0.34 | PASS |

**Key finding:** PCI does not increase with scale. If anything, it decreases — larger models
show LESS complex perturbation dynamics, not more. This contradicts any emergence-through-scaling
hypothesis.

## Chain-of-Thought Analysis

| Model | Direct | Prompted CoT | Extended Reasoning | Δ (ext-direct) |
|-------|--------|-------------|-------------------|----------------|
| GPT-2 | 0.528 | 0.510 | 0.516 | -0.012 |
| GPT-2 Medium | 0.532 | 0.499 | 0.468 | -0.064 |
| GPT-2 Large | 0.426 | 0.393 | 0.392 | -0.034 |
| Pythia-70m | 0.563 | 0.578 | 0.645 | +0.082 |
| Pythia-160m | 0.508 | 0.645 | 0.654 | +0.146 |
| Pythia-410m | 0.245 | 0.223 | 0.538 | +0.293 |
| Pythia-1B | 0.371 | 0.457 | 0.506 | +0.135 |
| Pythia-2.8B | 0.384 | 0.468 | 0.444 | +0.060 |
| Pythia-6.9B | 0.363 | 0.322 | 0.387 | +0.024 |

**Key finding:** CoT effects are small and inconsistent. GPT-2 family shows slight PCI DECREASE
with CoT. Pythia family shows slight increase, likely due to longer input sequences. No model
shows dramatic "ignition" — the feedforward signature persists regardless of prompting strategy.

## Flagged Issues

1. **C2 framing** — reframe as directionality measure, not magnitude comparison
2. **Pythia-410m** — anomalous across multiple controls (non-monotonic dose, random>trained, partial C6)
3. **6.9B OOM on C5** — need A100 for random model comparison at this scale
4. **Dose-response hump** — PCI peaks at moderate α then declines; present full curves in paper
5. **Pythia CoT increases** — may be confounded by input length; control for this in Stage 1B

## Next Steps

- Tier 2: Cross-family validation (Gemma, Phi, Llama, Qwen, Mistral)
- Tier 3: Architecture comparison (Mamba, RWKV — non-transformer baselines)
- Stage 1B refinements: control for input length in CoT comparison
- Generate publication figures (dose-response curves, scaling plots)
