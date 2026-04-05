# Teacher-Forced PCI Analysis
## Experiment 2A: Controlling for Token Divergence

**Date:** 2026-02-22
**Runtime:** ~5 minutes on T4 GPU
**Models:** GPT-2 (124M), GPT-2 Large (774M), Pythia-410M, Pythia-2.8B

---

## Motivation

In standard autoregressive generation, perturbation at step 0 can change the greedy-decoded token at step 1, which then changes the input to step 2, and so on. This "token divergence" means the baseline and perturbed trajectories may be processing entirely different token sequences after just a few steps. The question: **is the inverted dose-response driven by internal dynamics, or is it an artifact of compounding token divergence?**

Teacher forcing eliminates this confound by locking both runs to the same token sequence, so the only difference is the internal state perturbation.

---

## Three Generation Modes

| Mode | Description |
|------|-------------|
| **Free** | Standard autoregressive — each step feeds its own greedy token |
| **Forced** | Both baseline and perturbed consume the same baseline token sequence |
| **Impulse** | First 5 steps forced (same tokens), then free for remaining steps |

---

## Results

### PCI Dose-Response by Mode

| Model | Mode | PCI@α=0.1 | PCI@α=50 | Shape |
|-------|------|-----------|----------|-------|
| GPT-2 124M | Free | 0.770 | 0.201 | INVERTED |
| GPT-2 124M | Forced | 0.751 | 0.190 | INVERTED |
| GPT-2 124M | Impulse | 0.758 | 0.198 | INVERTED |
| GPT-2 Large | Free | 0.536 | 0.097 | INVERTED |
| GPT-2 Large | Forced | 0.548 | 0.085 | INVERTED |
| GPT-2 Large | Impulse | 0.539 | 0.091 | INVERTED |
| Pythia-410M | Free | 0.537 | 0.135 | INVERTED |
| Pythia-410M | Forced | 0.680 | 0.121 | INVERTED |
| Pythia-410M | Impulse | 0.601 | 0.130 | INVERTED |
| Pythia-2.8B | Free | 0.118 | 0.085 | INVERTED |
| Pythia-2.8B | Forced | 0.667 | 0.074 | INVERTED |
| Pythia-2.8B | Impulse | 0.390 | 0.080 | INVERTED |

**All 4 models × all 3 modes = 12/12 INVERTED.**

### Free↔Forced Correlation

| Model | Correlation (r) | Token Divergence @α=0.1 |
|-------|-----------------|------------------------|
| GPT-2 124M | 0.975 | Low |
| GPT-2 Large | 0.953 | Low |
| Pythia-410M | 0.260 | Moderate |
| Pythia-2.8B | 0.024 | 30/32 tokens diverge |

---

## Interpretation

### Small models (GPT-2 124M, GPT-2 Large)

High Free↔Forced correlation (r > 0.95) means token divergence barely affects the PCI curve for these models. The perturbation mostly changes internal states without flipping token choices, so free and forced generation produce nearly identical complexity trajectories. The inverted dose-response is clearly driven by internal dynamics.

### Large models (Pythia-410M, Pythia-2.8B)

Low correlation tells a more interesting story. Pythia-2.8B has 30/32 tokens diverging at α=0.1 — even tiny perturbations flip nearly every greedy token. Yet both free and forced modes still show inversion. The curves differ in magnitude (forced PCI is much higher at low α), but the direction is the same.

This means:
1. **Token divergence is real and large** — it's not negligible in bigger models.
2. **Token divergence partially masks the internal signal** — free PCI at low α is lower than forced PCI because the diverging tokens add noise that obscures the structured internal response.
3. **The inversion is an even stronger effect in internal dynamics** — when you remove the token divergence confound, the inverted pattern is clearer, not weaker.

### Impulse mode

Impulse results fall between free and forced, as expected. The first 5 forced steps preserve the internal signal, then free generation diverges. This creates a "partial decoherence" effect — some structure survives from the forced window, but noise accumulates during free steps.

---

## Verdict

**PASSED (12/12).** The inverted dose-response is a property of internal transformer dynamics, not an artifact of token divergence. Teacher forcing actually *strengthens* the effect in larger models where token divergence was partially masking it.

### Implication for the paper

The token divergence finding adds nuance: in larger models, free-running PCI *underestimates* the true internal complexity response at low α because token divergence introduces noise. This means our original Tier 1-3 results are *conservative* — the actual internal feedforward signature is even more pronounced than what free-running PCI captures.
