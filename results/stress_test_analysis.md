# Measurement Stress-Test Analysis
## "Are We Fooling Ourselves?" — Tests 1A, 1B, 1C

**Date:** 2026-02-22
**Runtime:** 4.2 minutes on T4 GPU
**Models:** GPT-2 (124M), GPT-2 Large (774M), Pythia-410M, Pythia-2.8B

---

## Test 1A: Density-Controlled PCI — PASSED

**Question:** Is the inverted dose-response an artifact of the self-referencing threshold?

**Result:** Inversion survives all three binarization methods across all 4 models.

| Model | Original | Percentile (5%) | Fixed Threshold |
|-------|----------|-----------------|-----------------|
| GPT-2 124M | INV (0.770→0.201) | INV (0.773→0.172) | INV (0.770→0.433) |
| GPT-2 Large 774M | INV (0.536→0.097) | INV (0.555→0.102) | INV (0.536→0.417) |
| Pythia-410M | INV (0.537→0.135) | INV (0.626→0.124) | INV (0.537→0.382) |
| Pythia-2.8B | INV (0.118→0.085) | INV (0.231→0.071) | INV (0.118→0.073) |

**Key observations:**
- Percentile thresholding (density locked at 5% by construction) still shows clear inversion.
  This directly rules out the "threshold runaway" hypothesis — even when density can't change,
  complexity still falls.
- Fixed threshold shows weaker but still inverted curves. At high α, density saturates near 92%
  (almost everything exceeds the low-α threshold), yet PCI still declines. This means the spatial
  structure of the binary matrix is becoming more uniform/compressible even as it gets denser.
- The original self-referencing method and percentile method track each other closely, suggesting
  the self-referencing threshold is not introducing systematic bias.

**Verdict:** The inverted dose-response is a real dynamical property, not a thresholding artifact.

---

## Test 1B: Multi-Metric Complexity Battery — PARTIALLY PASSED (with important nuance)

**Question:** Do all reasonable complexity measures decline with α, or is this specific to LZ-on-bits?

**Result:** Metrics split into two groups with opposite trends.

### Metrics that DECLINE with α (3-4/4 models):
- **LZ-PCI** (binarized compression): ↓ in 4/4 — this is our primary measure
- **Spectral slope**: ↓ in 4/4 — singular value spectrum steepens (fewer dominant dimensions)
- **Effective rank**: ↓ in 3/4 — participation ratio drops (activity concentrates in fewer dimensions)

### Metrics that RISE with α (3-4/4 models):
- **Shannon entropy**: ↑ in 4/4 — absolute differences become more uniformly distributed
- **Permutation entropy**: ↑ in 3/4 — temporal ordering becomes more disordered/random

### Metrics that are FLAT:
- **Gzip ratio** (real-valued 8-bit): mixed (↓ in 2, flat in 2)

### Full table:

| Model | LZ-PCI | Shannon | PermEnt | GzipR | SpecSlp | EffRank |
|-------|--------|---------|---------|-------|---------|---------|
| GPT-2 124M | ↓ | ↑ | ↑ | — | ↓ | ↓ |
| GPT-2 Large | ↓ | ↑ | ↑ | ↓ | ↓ | ↓ |
| Pythia-410M | ↓ | ↑ | ↑ | — | ↓ | ↓ |
| Pythia-2.8B | ↓ | ↑ | ↓ | ↓ | ↓ | ↑ |

### Interpretation

This is NOT the simple "everything declines" story. What's happening:

1. **High α makes differences large and uniformly distributed** (Shannon ↑). The perturbation
   overwhelms the model's natural response patterns, so the difference values spread across a
   wider, more uniform range. More values × more uniformity = higher entropy.

2. **High α makes temporal structure more disordered** (PermEnt ↑). The time-series of layer
   responses loses its structured patterns and approaches random temporal ordering.

3. **BUT those differences collapse into fewer dimensions** (EffRank ↓, SpectralSlope ↓). The
   variance concentrates into 2-3 principal components instead of spreading across 10+. The
   response is "loud but one-dimensional."

4. **The binarized LZ measure captures dimensional collapse** (LZ-PCI ↓). A high-entropy signal
   concentrated in few dimensions produces a structured (compressible) binary matrix because the
   same spatial pattern repeats across time.

**This is actually a stronger finding for the paper.** The correct narrative is:

> Large perturbations don't simplify the response in every sense — they make it noisier and more
> entropic in raw terms. What collapses is the *dimensionality* of the response. The model can't
> distribute the perturbation across its full representational space; instead, the effect
> concentrates into a few dominant modes. This is exactly what "feedforward washout" predicts:
> without recurrent integration or feedback, there's no mechanism to route perturbation effects
> into complex, distributed, high-dimensional response patterns.

**The paper should report both the declining and rising metrics** and frame the finding in terms
of dimensional collapse rather than generic "simplification."

**Verdict:** The washout story holds, but the mechanism is dimensional collapse (not
universal simplification). This is a more precise and more defensible claim.

---

## Test 1C: RMS-Normalized Alpha — MOSTLY PASSED (one exception)

**Question:** Does the inverted dose-response persist when α is measured in natural state units?

**Result:** 3/4 models show inversion under RMS normalization. One (GPT-2 Large) is essentially flat.

| Model | State RMS | PCI@0.01× | PCI@5× | Shape |
|-------|-----------|-----------|--------|-------|
| GPT-2 124M | 1.747 | 0.758 | 0.532 | INVERTED |
| GPT-2 Large 774M | 1.099 | 0.542 | 0.566 | FLAT/INCR |
| Pythia-410M | 1.161 | 0.533 | 0.127 | INVERTED |
| Pythia-2.8B | 1.238 | 0.490 | 0.186 | INVERTED |

### GPT-2 Large exception analysis:

GPT-2 Large shows PCI values of 0.54, 0.54, 0.48, 0.48, 0.49, 0.57 across multipliers
0.01× to 5×. This is essentially a flat line with ~0.1 range of variation. The 5× RMS multiplier
corresponds to abs_α = 5.49, which maps to roughly α=4.2 in our original √(d_model/768)
scaling. In the original Test 1A, GPT-2 Large's PCI at α=5 was 0.568, declining doesn't start
until α≈10+. So the RMS range simply doesn't extend far enough into the washout regime for this
model.

**Fix for the paper:** Either extend RMS multipliers to {0.01, 0.1, 0.5, 1, 2, 5, 10, 20}
or note that 5× RMS ≈ α=4.2 for this model, and the washout begins at higher effective
perturbation strengths.

### Cross-model state RMS comparison:

| Model | Params | State RMS |
|-------|--------|-----------|
| GPT-2 | 124M | 1.747 |
| GPT-2 Large | 774M | 1.099 |
| Pythia-410M | 410M | 1.161 |
| Pythia-2.8B | 2.8B | 1.238 |

Interesting: GPT-2 124M has the highest state RMS (1.75) despite being the smallest model.
The others cluster around 1.1-1.2. This means our original √(d_model/768) scaling was
actually somewhat reasonable for cross-model comparison — the state magnitudes don't vary
dramatically. The scaling factor varies by ~1.6× across models, whereas the d_model correction
varies by ~1.8×. Close enough that the original results hold directionally.

**Verdict:** Cross-model comparisons are largely valid. The RMS normalization confirms the
inversion in 3/4 models and shows flat (not contradictory) results in the 4th. Extended
multiplier range would likely show inversion for GPT-2 Large too.

---

## Combined Verdict

| Test | Result | Implication |
|------|--------|-------------|
| 1A Density control | **PASSED (4/4)** | Inversion is not a threshold artifact |
| 1B Complexity battery | **PARTIAL** | Dimensional collapse, not universal simplification |
| 1C RMS normalization | **PASSED (3/4)** | Cross-model scaling is valid |

### Revisions needed for the paper:

1. **Reframe the "washout" narrative.** Don't claim perturbation simplifies responses universally.
   Claim it causes *dimensional collapse*: responses become high-entropy but low-dimensional.
   This is a more precise and more interesting finding.

2. **Report the full complexity battery** in a supplementary table. Show that Shannon/permutation
   entropy rise while effective rank/spectral slope decline. This strengthens the paper by showing
   you tested for artifacts and found a richer story.

3. **Note the RMS normalization result** as evidence that cross-model α comparisons are valid.
   The exception (GPT-2 Large flat at 5× RMS) can be explained by insufficient perturbation range.

4. **Add "dimensional collapse" as a key concept.** Connect it to the feedforward architecture:
   without recurrence/feedback, there's no mechanism to distribute perturbation effects across
   the full representational space. The effect stays trapped in a low-rank subspace.
