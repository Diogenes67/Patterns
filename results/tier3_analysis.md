# Tier 3 Analysis: Cross-Architecture Comparison

## Models Tested

| Model | Params | Architecture | State Type |
|-------|--------|-------------|------------|
| RWKV v4 430M | 430M | RNN (recurrent) | 5 state tensors (batch, hidden, layers) |
| RWKV v4 1.5B | 1.5B | RNN (recurrent) | 5 state tensors |
| RWKV v4 3B | 3B | RNN (recurrent) | 5 state tensors |
| Mamba 790M | 790M | SSM (selective state space) | MambaCache: ssm_states + conv_states per layer |
| Mamba 2.8B | 2.8B | SSM (selective state space) | MambaCache: ssm_states + conv_states per layer |

135 results total. Runtime: 10.8 minutes on T4 GPU.

---

## Key Finding: Three Distinct Perturbation Signatures

All architectures show INVERTED dose-response (feedforward-like), but the **shape** of the inversion differs in theoretically meaningful ways.

### 1. RWKV (RNN): "Inverted with Complexity Floor"

```
α=0.1:  PCI ≈ 0.40–0.58  (high)
α=1–5:  PCI drops to 0.07–0.09
α=10+:  PCI PLATEAUS at ~0.07–0.09 (NEVER reaches zero)
```

The recurrent state has **attractor dynamics** — even massive perturbation can't destroy all organized structure. The system settles into a basin of attraction with nonzero residual complexity.

Floor values by scale:
- 430M: floor = 0.088
- 1.5B: floor = 0.075
- 3B: floor = 0.068

**Floor decreases with scale** — larger RNNs have lower-complexity attractors.

### 2. Mamba (SSM): "Inverted with Catastrophic Washout"

```
α=0.1–2:  PCI ≈ 0.35–0.41  (PLATEAU — robust at low perturbation)
α=5:      PCI drops sharply (0.24 for 790M, 0.15 for 2.8B)
α=10:     PCI near zero (0.08 for 790M, 0.03 for 2.8B)
α=25+:    PCI = 0.000 (COMPLETE washout)
```

Mamba shows a **cliff** — the selective state space is robust to small perturbations but catastrophically fails at a threshold. Unlike RWKV, there is NO complexity floor. The state gets completely destroyed.

### 3. Transformers (from Tier 1/2): "Monotonic Decline"

```
α=0.1:   PCI ≈ 0.30–0.55
α=1–200: PCI monotonically declines toward 0.00–0.02
```

Transformers show gradual, monotonic decline. No plateau at low alphas (unlike Mamba), no floor at high alphas (unlike RWKV). The KV cache perturbation simply washes out linearly.

---

## Cross-Architecture Dose-Response Table

| Model | Arch | PCI@0.1 | PCI@10 | PCI@200 | Peak | Floor | Shape |
|-------|------|---------|--------|---------|------|-------|-------|
| RWKV 430M | RNN | 0.585 | 0.088 | 0.088 | 0.585 | 0.088 | Inverted + floor |
| RWKV 1.5B | RNN | 0.404 | 0.073 | 0.074 | 0.404 | 0.075 | Inverted + floor |
| RWKV 3B | RNN | 0.575 | 0.071 | 0.068 | 0.575 | 0.068 | Inverted + floor |
| Mamba 790M | SSM | 0.370 | 0.078 | 0.000 | 0.388 | 0.000 | Inverted + cliff |
| Mamba 2.8B | SSM | 0.411 | 0.028 | 0.000 | 0.411 | 0.000 | Inverted + cliff |

---

## C2 Layer Specificity

### RWKV: Last-layer spike
All three RWKV models show dramatically higher PCI when perturbing the **last layer**:
- 430M: layer 23/24 → PCI=0.583, spread=0.345 (vs 0.07–0.09 for other layers)
- 1.5B: layer 23/24 → PCI=0.350, spread=0.100
- 3B: layer 31/32 → PCI=0.556, spread=0.347

This suggests the last layer's recurrent state is the "bottleneck" — perturbing it has outsized impact because all downstream computation depends on it.

### Mamba: Gradient toward later layers
Mamba shows a more gradual increase toward later layers:
- 790M: layers [0,12,24,36,47] → PCI [0.11, 0.08, 0.11, 0.21, 0.31]
- 2.8B: layers [0,16,32,48,63] → PCI [0.05, 0.03, 0.08, 0.29, 0.29]

Later layers matter more, but the effect is less extreme than RWKV's last-layer spike.

---

## CoT Effects

Negligible across all architectures, consistent with Tier 1/2:

| Model | Direct | Prompted CoT | Extended Reasoning |
|-------|--------|-------------|-------------------|
| RWKV 430M | 0.087 | 0.088 | 0.089 |
| RWKV 1.5B | 0.074 | 0.073 | 0.072 |
| RWKV 3B | 0.069 | 0.069 | 0.068 |
| Mamba 790M | 0.058 | 0.061 | 0.065 |
| Mamba 2.8B | 0.030 | 0.035 | 0.036 |

No architecture shows "ignition" — the step-change increase in complexity that CoT should produce if it generated consciousness-like dynamics.

---

## Scale Effects Within Architecture

### RWKV scaling (430M → 1.5B → 3B):
- PCI@10: 0.088 → 0.073 → 0.071 (decreasing — larger = less complex response)
- Floor: 0.088 → 0.075 → 0.068 (decreasing)
- PCI@0.1: 0.585 → 0.404 → 0.575 (non-monotonic at low α)

### Mamba scaling (790M → 2.8B):
- PCI@10: 0.078 → 0.028 (sharp decrease)
- PCI@0.1: 0.370 → 0.411 (slight increase)

Both architectures show decreasing PCI with scale at moderate/high perturbation, consistent with the transformer finding.

---

## Theoretical Interpretation

### What the complexity floor means
RWKV's nonzero floor suggests it has genuine **attractor dynamics** — the recurrent state converges to organized patterns even after perturbation. This is qualitatively different from transformers and Mamba, where perturbation can completely destroy organized dynamics.

However, this is NOT the same as consciousness-like dynamics. A conscious system should show INCREASING PCI with perturbation (up to a point) — the perturbation should "wake up" the system and produce complex, differentiated responses. RWKV's floor is just the system settling into a fixed attractor, not generating new complexity.

### What Mamba's cliff means
Mamba's selective state space mechanism is "all or nothing" — it either preserves state (at low perturbation) or completely loses it (at high perturbation). There's no graceful degradation. This is consistent with the SSM's mathematical structure: the selective mechanism amplifies or suppresses state updates based on input relevance, and perturbation noise doesn't look like "relevant input."

### The universal result
Despite genuine architectural differences in state handling:
- RNNs: persistent recurrent state with attractor dynamics
- SSMs: selective state space with gating
- Transformers: ephemeral KV cache with attention

**ALL show the feedforward signature**: inverted dose-response, no ignition with CoT, unidirectional perturbation propagation. The common factor is that ALL these architectures process information in a fundamentally feedforward manner during inference, even if their state mechanisms differ.

---

## Summary Statistics

- Models tested: 5 (3 RWKV + 2 Mamba)
- Total results: 135
- C1 Sham: 5/5 PASS (all architectures)
- C3 Inverted dose-response: 5/5 (universal)
- C4 Reproducibility: 5/5 PASS
- CoT ignition: 0/5 (none)

Combined with Tier 1 (9 transformers) and Tier 2 (8 cross-family transformers):
- **22 models tested across 3 architecture types**
- **Inverted dose-response: 22/22 (100%)**
- **CoT ignition: 0/22 (0%)**

The feedforward signature is universal across current AI architectures.
