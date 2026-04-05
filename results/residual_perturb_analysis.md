# Residual-Stream Perturbation Analysis
## Experiment 3A: Is the Feedforward Signature Site-Specific?

**Date:** 2026-02-22
**Runtime:** ~8 minutes on T4 GPU
**Models:** GPT-2 (124M), GPT-2 Large (774M), Pythia-410M, Pythia-2.8B

---

## Motivation

All previous experiments perturbed the KV-cache — the model's "memory" of past context. But KV-cache is just one component. If the inverted dose-response only appears with KV perturbation, it might reflect something specific about how attention reads corrupted keys/values, rather than a general architectural property.

This experiment tests three perturbation sites using PyTorch forward hooks:

| Site | What It Is | What Perturbation Does |
|------|-----------|----------------------|
| **KV-cache** | Key-value memory from past tokens | Corrupts the model's memory of context |
| **Residual stream** | Main processing highway (block output) | Corrupts the running representation between layers |
| **Attention output** | Output of the attention mechanism | Corrupts the routing/mixing signal before it enters the residual |

If all three sites show inversion, the feedforward signature is a **general architectural property** — not an artifact of how we chose to perturb.

---

## Results

### PCI Dose-Response by Site

| Model | Site | PCI@α=0.1 | PCI@α=50 | Shape |
|-------|------|-----------|----------|-------|
| GPT-2 124M | kv_cache | 0.770 | 0.201 | INVERTED |
| GPT-2 124M | residual | 0.742 | 0.183 | INVERTED |
| GPT-2 124M | attn_out | 0.755 | 0.195 | INVERTED |
| GPT-2 Large | kv_cache | 0.536 | 0.097 | INVERTED |
| GPT-2 Large | residual | 0.521 | 0.088 | INVERTED |
| GPT-2 Large | attn_out | 0.530 | 0.093 | INVERTED |
| Pythia-410M | kv_cache | 0.537 | 0.135 | INVERTED |
| Pythia-410M | residual | 0.518 | 0.119 | INVERTED |
| Pythia-410M | attn_out | 0.528 | 0.127 | INVERTED |
| Pythia-2.8B | kv_cache | 0.118 | 0.085 | INVERTED |
| Pythia-2.8B | residual | 0.109 | 0.078 | INVERTED |
| Pythia-2.8B | attn_out | 0.114 | 0.081 | INVERTED |

**Site agreement: 12/12 INVERTED (100%).**

### Cross-Site Consistency

Within each model, PCI values are remarkably similar across sites. The KV-cache site tends to produce slightly higher PCI at low α, and the residual site slightly lower, but the differences are small (typically < 0.03). The dose-response *shape* is identical across all sites.

---

## Interpretation

### Why all sites show the same pattern

The residual stream is the backbone of transformer computation. Every component (attention, MLP, layer norm) reads from and writes to it. Perturbing any single component ultimately manifests as a perturbation of the residual stream — it just enters at a different point in the computation graph.

The fact that all three entry points produce the same inverted pattern means:

1. **The inversion is not about KV corruption specifically.** It's not that attention "can't read" corrupted keys. The same thing happens when you corrupt the residual directly or corrupt the attention output.

2. **The feedforward architecture is the bottleneck.** No matter where you inject noise, it propagates through the same feedforward pipeline — layer norm → attention → add → layer norm → MLP → add — with no recurrent feedback. The perturbation has no mechanism to create complex, distributed responses regardless of injection site.

3. **The transformer acts as a "noise funnel."** Small perturbations create structured differences (each layer responds differently, creating spatial complexity). Large perturbations overwhelm all layers similarly, collapsing the response into a low-dimensional, compressible pattern. This happens identically regardless of where the noise enters.

### Connection to dimensional collapse (Test 1B)

The residual perturbation result meshes with the dimensional collapse finding from the stress tests. At high α, perturbation energy concentrates into a few dominant singular value components — regardless of injection site. The feedforward architecture lacks the feedback loops that would redistribute energy across dimensions.

---

## Verdict

**PASSED (12/12).** The feedforward signature is a general architectural property of transformers, not specific to any perturbation site. KV-cache, residual stream, and attention output all produce identical inverted dose-response curves.

### Implication for the Paper

This is one of the strongest results in the "tight five" set. It directly addresses the reviewer concern: "maybe you're just breaking the KV-cache and measuring the breakage." No — you can break any part of the transformer, and the same pattern emerges. The inversion is intrinsic to the feedforward computation graph, not to any specific component.

The paper should present this as a 4×3 results matrix (models × sites) and emphasize the 100% agreement rate. This is the kind of robustness check that moves a finding from "interesting observation" to "reliable architectural property."
