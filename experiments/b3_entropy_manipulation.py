"""
B3-entropy: Synthetic entropy manipulation
==========================================
Replaces the confounded vocabulary sweep (B3-vocab) with a clean
causal manipulation of predictive entropy.

Design:
  - Sequences generated from order-2 Markov chains over a fixed
    256-token alphabet.
  - 5 entropy levels: H ≈ {1.0, 2.0, 3.0, 4.0, 6.0} bits/token,
    set by interpolating each context's transition row between a
    near-deterministic base and uniform.
  - Same architecture for all conditions: 12L, d=512, 8 heads,
    d_ff=2048, vocab=256.  Embedding parameters identical across
    conditions (no token remapping, no collision confound).
  - Same training budget: 10K steps, batch=16, seq_len=128, 3 seeds.
  - Causal (AR) mask throughout — the question is how entropy
    interacts with hourglass depth, not which mask produces it.

Prediction (from the vocab sweep):
  Higher predictive entropy → deeper hourglass (lower R_ex0),
  because larger output uncertainty demands stronger edge-layer
  amplification and middle-layer compression.

5 conditions × 3 seeds = 15 runs.
On one H100 with a 256-token vocab and small model: ~20 min/run,
~5 GPU hours total.

Jupyter usage: paste into GPU cell, run.
Set QUICK_TEST = True for fast validation (2K steps, 1 seed).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import time
import sys
import gc
import json
import os

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════

QUICK_TEST = False
N_SEEDS = 3
SKIP_EXISTING = True
RESULTS_DIR = "results/b3_entropy"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED_BASE = 77
VOCAB_SIZE = 256        # fixed small alphabet — no tokenizer needed
MARKOV_ORDER = 2        # condition on previous 2 tokens

MODEL_CFG = {
    "n_layers": 12, "d_model": 512, "n_heads": 8, "d_ff": 2048,
    "seq_len": 128, "batch_size": 16, "n_steps": 10000,
    "lr": 3e-4, "warmup_steps": 500,
}

# Target entropy levels in bits per token
ENTROPY_LEVELS = {
    "H1": 1.0,
    "H2": 2.0,
    "H3": 3.0,
    "H4": 4.0,
    "H6": 6.0,
}

# Measurement settings
PROBE_DIM = 32
PI_ITERS = 15
N_PROFILE_INPUTS = 25
PROFILE_EVERY = 1000


def log(msg):
    print(msg)
    sys.stdout.flush()


# ═══════════════════════════════════════════════════════════════
# MARKOV CHAIN DATA GENERATION
# ═══════════════════════════════════════════════════════════════

def build_transition_matrix(target_entropy_bits, vocab_size, order, rng):
    """Build a transition tensor T[context] -> distribution over next token.

    For order=2, context is (x_{t-2}, x_{t-1}), so T has shape
    (V^order, V).  Each row is a probability distribution whose
    entropy is approximately target_entropy_bits.

    Method: for each context, sample a deterministic "base" token,
    then mix with uniform:
      p = (1 - alpha) * one_hot(base) + alpha * uniform(V)
    The entropy of this mixture is:
      H = -[(1-alpha+alpha/V) log2(1-alpha+alpha/V)
            + (V-1)(alpha/V) log2(alpha/V)]
    We solve for alpha numerically.
    """
    max_entropy = np.log2(vocab_size)  # 8 bits for V=256
    target = min(target_entropy_bits, max_entropy - 0.01)

    # Binary search for alpha that gives target entropy
    def row_entropy(alpha):
        p_peak = 1.0 - alpha + alpha / vocab_size
        p_rest = alpha / vocab_size
        h = -p_peak * np.log2(p_peak + 1e-30)
        h -= (vocab_size - 1) * p_rest * np.log2(p_rest + 1e-30)
        return h

    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if row_entropy(mid) < target:
            lo = mid
        else:
            hi = mid
    alpha = (lo + hi) / 2
    actual_entropy = row_entropy(alpha)

    n_contexts = vocab_size ** order
    T = np.zeros((n_contexts, vocab_size), dtype=np.float32)

    for ctx in range(n_contexts):
        base_token = rng.integers(0, vocab_size)
        row = np.full(vocab_size, alpha / vocab_size, dtype=np.float32)
        row[base_token] += (1.0 - alpha)
        T[ctx] = row

    # Verify
    entropies = -np.sum(T * np.log2(T + 1e-30), axis=1)
    mean_h = entropies.mean()

    log(f"    Target H={target_entropy_bits:.1f} bits → alpha={alpha:.4f}, "
        f"actual mean H={mean_h:.3f} bits")

    return T, actual_entropy


def generate_sequences(T, n_seqs, seq_len, order, vocab_size, rng):
    """Generate sequences from the Markov chain defined by T."""
    seqs = np.zeros((n_seqs, seq_len), dtype=np.int64)

    # Random initial context
    seqs[:, :order] = rng.integers(0, vocab_size, size=(n_seqs, order))

    for t in range(order, seq_len):
        # Compute context index
        ctx = np.zeros(n_seqs, dtype=np.int64)
        for k in range(order):
            ctx = ctx * vocab_size + seqs[:, t - order + k]

        # Sample next token from T[ctx]
        probs = T[ctx]  # (n_seqs, vocab_size)
        cumprobs = np.cumsum(probs, axis=1)
        u = rng.random(n_seqs)[:, None]
        next_tokens = (cumprobs < u).sum(axis=1).astype(np.int64)
        next_tokens = np.clip(next_tokens, 0, vocab_size - 1)
        seqs[:, t] = next_tokens

    return seqs


def prepare_data(target_entropy, n_train=20000, n_val=2000):
    """Build train/val data for one entropy condition."""
    rng = np.random.default_rng(SEED_BASE + int(target_entropy * 1000))

    log(f"  Building Markov chain (order={MARKOV_ORDER}, V={VOCAB_SIZE})...")
    T, actual_h = build_transition_matrix(
        target_entropy, VOCAB_SIZE, MARKOV_ORDER, rng)

    log(f"  Generating {n_train} train + {n_val} val sequences...")
    train_seqs = generate_sequences(
        T, n_train, MODEL_CFG["seq_len"], MARKOV_ORDER, VOCAB_SIZE, rng)
    val_seqs = generate_sequences(
        T, n_val, MODEL_CFG["seq_len"], MARKOV_ORDER, VOCAB_SIZE, rng)

    train_tokens = [torch.tensor(s, dtype=torch.long) for s in train_seqs]
    val_tokens = [torch.tensor(s, dtype=torch.long) for s in val_seqs]

    return train_tokens, val_tokens, T, actual_h


# ═══════════════════════════════════════════════════════════════
# MODEL — same architecture as B1, smaller vocab
# ═══════════════════════════════════════════════════════════════

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x, attn_mask=None):
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask)
        x = x + attn_out
        h = self.ln2(x)
        x = x + self.mlp(h)
        return x


class EntropyTransformer(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or MODEL_CFG
        self.cfg = cfg
        d = cfg["d_model"]
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d)
        self.pos_emb = nn.Embedding(cfg["seq_len"], d)
        self.drop = nn.Dropout(0.1)
        self.blocks = nn.ModuleList([
            TransformerBlock(d, cfg["n_heads"], cfg["d_ff"])
            for _ in range(cfg["n_layers"])
        ])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB_SIZE, bias=False)
        # No weight tying — vocab is small, tying would over-constrain
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, input_ids, attn_mask=None):
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits


# ═══════════════════════════════════════════════════════════════
# MEASUREMENT
# ═══════════════════════════════════════════════════════════════

def autograd_sigma1_profile(model, n_inputs=N_PROFILE_INPUTS, probe_dim=PROBE_DIM,
                             n_iters=PI_ITERS):
    model.eval()
    layers = list(model.blocks)
    n_layers = len(layers)
    seq_len = model.cfg["seq_len"]
    all_profiles = []

    for inp_idx in range(n_inputs):
        torch.manual_seed(SEED_BASE + inp_idx * 1000)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, seq_len), device=DEVICE)

        captured = [None] * n_layers
        hooks = []
        for idx, layer in enumerate(layers):
            def make_hook(i):
                def hook_fn(module, args):
                    inp = args[0] if isinstance(args, tuple) else args
                    captured[i] = inp.detach().clone()
                return hook_fn
            hooks.append(layer.register_forward_pre_hook(make_hook(idx)))

        with torch.no_grad():
            model(input_ids)

        for h in hooks:
            h.remove()

        profile = []
        for layer_idx in range(n_layers):
            layer_input = captured[layer_idx]
            if layer_input is None:
                profile.append(0.0)
                continue
            layer = layers[layer_idx]

            def layer_fn(inp, _layer=layer):
                out = _layer(inp)
                if isinstance(out, tuple):
                    out = out[0]
                return out

            try:
                from torch.func import jvp as func_jvp, vmap

                def single_jvp(v, _x=layer_input, _fn=layer_fn):
                    _, jv = func_jvp(_fn, (_x,), (v.unsqueeze(0),))
                    return jv.squeeze(0)

                torch.manual_seed(SEED_BASE)
                V = torch.randn(probe_dim, *layer_input.shape[1:],
                                device=DEVICE, dtype=layer_input.dtype)
                norms = V.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
                V = V / (norms + 1e-12)

                for _ in range(n_iters):
                    jvp_batch = vmap(single_jvp)(V)
                    sigmas = jvp_batch.float().flatten(1).norm(dim=1)
                    V = (jvp_batch / (sigmas.unsqueeze(-1).unsqueeze(-1) + 1e-12)).to(layer_input.dtype)

                sigma1 = float(sigmas.max().item())

            except (ImportError, RuntimeError):
                from torch.func import jvp as func_jvp

                torch.manual_seed(SEED_BASE)
                V = torch.randn(probe_dim, *layer_input.shape[1:],
                                device=DEVICE, dtype=layer_input.dtype)
                norms = V.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1)
                V = V / (norms + 1e-12)

                for _ in range(n_iters):
                    jvps = []
                    for p in range(probe_dim):
                        _, jv = func_jvp(layer_fn, (layer_input,), (V[p:p+1],))
                        jvps.append(jv.detach())
                    jvp_batch = torch.cat(jvps, dim=0)
                    sigmas = jvp_batch.float().flatten(1).norm(dim=1)
                    V = (jvp_batch / (sigmas.unsqueeze(-1).unsqueeze(-1) + 1e-12)).to(layer_input.dtype)

                sigma1 = float(sigmas.max().item())

            profile.append(sigma1)
        all_profiles.append(profile)

    mean_profile = np.mean(all_profiles, axis=0)
    model.train()
    return mean_profile, all_profiles


def compute_R(profile):
    n = len(profile)
    t1, t2 = n // 3, 2 * n // 3
    mid = np.mean(profile[t1:t2])
    edge = np.mean(np.concatenate([profile[:t1], profile[t2:]]))
    return float(mid / edge) if edge > 0 else float('inf')


def compute_R_ex0(profile):
    p = np.array(profile[1:])
    n = len(p)
    if n < 3:
        return float('inf')
    t1, t2 = n // 3, 2 * n // 3
    mid = np.mean(p[t1:t2])
    edge = np.mean(np.concatenate([p[:t1], p[t2:]]))
    return float(mid / edge) if edge > 0 else float('inf')


# ═══════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════

def causal_mask(seq_len, device):
    return torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()


def get_lr(step, cfg):
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * step / cfg["warmup_steps"]
    progress = (step - cfg["warmup_steps"]) / (cfg["n_steps"] - cfg["warmup_steps"])
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * progress))


def run_single(condition_name, target_entropy, seed, train_tokens, val_tokens,
               actual_entropy, outdir):
    cfg = MODEL_CFG.copy()
    if QUICK_TEST:
        cfg["n_steps"] = 2000

    log(f"\n{'='*60}")
    log(f"  {condition_name} (H={target_entropy:.1f} bits) | seed {seed}")
    log(f"  {cfg['n_layers']}L, d={cfg['d_model']}, V={VOCAB_SIZE}, {cfg['n_steps']} steps")
    log(f"{'='*60}")

    torch.manual_seed(SEED_BASE + seed * 1000 + int(target_entropy * 100))
    np.random.seed(SEED_BASE + seed * 1000 + int(target_entropy * 100))

    model = EntropyTransformer(cfg).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  Parameters: {n_params / 1e6:.1f}M")

    # Profile at init
    log("  Profiling at init...")
    init_profile, _ = autograd_sigma1_profile(model, n_inputs=10)
    init_R = compute_R(init_profile)
    init_R_ex0 = compute_R_ex0(init_profile)
    log(f"  Init: R={init_R:.4f} R_ex0={init_R_ex0:.4f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                   weight_decay=0.1, betas=(0.9, 0.95))
    attn_mask = causal_mask(cfg["seq_len"], DEVICE)

    model.train()
    data_idx = 0
    t0 = time.time()
    history = {"step": [], "train_loss": [], "val_loss": [], "R": [], "R_ex0": [], "lr": []}
    profile_history = {"init": {"profile": init_profile.tolist(), "R": init_R, "R_ex0": init_R_ex0}}

    for step in range(1, cfg["n_steps"] + 1):
        lr = get_lr(step, cfg)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        batch = torch.stack([
            train_tokens[(data_idx + i) % len(train_tokens)]
            for i in range(cfg["batch_size"])
        ]).to(DEVICE)
        data_idx += cfg["batch_size"]

        # AR loss
        logits = model(batch, attn_mask=attn_mask)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, VOCAB_SIZE),
                               shift_labels.view(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % PROFILE_EVERY == 0 or step == cfg["n_steps"]:
            # Validation loss
            model.eval()
            val_losses = []
            bs = cfg["batch_size"]
            with torch.no_grad():
                for b in range(min(30, len(val_tokens) // bs)):
                    vbatch = torch.stack([
                        val_tokens[(b * bs + i) % len(val_tokens)]
                        for i in range(bs)
                    ]).to(DEVICE)
                    vlogits = model(vbatch, attn_mask=attn_mask)
                    vl = F.cross_entropy(vlogits[:, :-1].reshape(-1, VOCAB_SIZE),
                                         vbatch[:, 1:].reshape(-1))
                    val_losses.append(vl.item())
            val_loss = np.mean(val_losses)
            model.train()

            log(f"  Profiling at step {step}...")
            profile, _ = autograd_sigma1_profile(model, n_inputs=N_PROFILE_INPUTS)
            R = compute_R(profile)
            R_ex0 = compute_R_ex0(profile)
            elapsed = time.time() - t0

            history["step"].append(step)
            history["train_loss"].append(loss.item())
            history["val_loss"].append(val_loss)
            history["R"].append(R)
            history["R_ex0"].append(R_ex0)
            history["lr"].append(lr)
            profile_history[step] = {
                "profile": profile.tolist(), "R": R, "R_ex0": R_ex0,
            }

            log(f"  step {step:6d} | train={loss.item():.4f} val={val_loss:.4f} "
                f"R={R:.4f} R_ex0={R_ex0:.4f} [{elapsed:.0f}s]")
            log(f"    profile: {[f'{s:.2f}' for s in profile]}")

        elif step % 500 == 0:
            elapsed = time.time() - t0
            rate = step / elapsed
            eta = (cfg["n_steps"] - step) / rate
            log(f"  step {step:6d} | loss={loss.item():.4f} lr={lr:.2e} "
                f"[{elapsed:.0f}s, ~{eta:.0f}s left]")

    final_profile = profile_history[cfg["n_steps"]]["profile"]
    final_R = profile_history[cfg["n_steps"]]["R"]
    final_R_ex0 = compute_R_ex0(np.array(final_profile))
    final_val = history["val_loss"][-1]

    # Theoretical Bayes-optimal loss for this entropy level
    # For an order-2 Markov chain, the model can in principle achieve
    # cross-entropy = H (in nats: H_bits * ln(2))
    bayes_optimal_nats = actual_entropy * np.log(2)

    result = {
        "experiment": "b3_entropy",
        "condition": condition_name,
        "target_entropy_bits": target_entropy,
        "actual_entropy_bits": actual_entropy,
        "bayes_optimal_nats": round(bayes_optimal_nats, 4),
        "seed": seed,
        "n_params": n_params,
        "n_layers": cfg["n_layers"],
        "d_model": cfg["d_model"],
        "vocab_size": VOCAB_SIZE,
        "markov_order": MARKOV_ORDER,
        "n_steps": cfg["n_steps"],
        "init_R": init_R,
        "init_R_ex0": init_R_ex0,
        "init_profile": init_profile.tolist(),
        "final_R": final_R,
        "final_R_ex0": final_R_ex0,
        "final_profile": final_profile,
        "final_val_loss": final_val,
        "excess_loss_nats": round(final_val - bayes_optimal_nats, 4),
        "is_hourglass": final_R < 0.80,
        "is_hourglass_ex0": final_R_ex0 < 0.80,
        "profile_history": profile_history,
        "history": history,
        "time_s": round(time.time() - t0),
    }

    fname = f"{condition_name}_seed{seed}.json"
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, fname), "w") as f:
        json.dump(result, f, indent=2)
    log(f"  Saved: {fname}")
    log(f"  RESULT: {condition_name} R_ex0={final_R_ex0:.4f} "
        f"({'HOURGLASS' if final_R_ex0 < 0.80 else 'NO hourglass'}) "
        f"val={final_val:.4f} (Bayes={bayes_optimal_nats:.4f})")

    del model, optimizer
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return result


# ═══════════════════════════════════════════════════════════════
# ANALYSIS
# ═══════════════════════════════════════════════════════════════

def analyze_results(all_results):
    from collections import defaultdict
    from scipy import stats as scipy_stats

    log(f"\n{'='*70}")
    log("B3 ENTROPY MANIPULATION ANALYSIS")
    log(f"{'='*70}")

    by_cond = defaultdict(list)
    for r in all_results:
        by_cond[r["condition"]].append(r)

    # Summary table
    log(f"\n  {'Condition':<8} {'H target':>8} {'H actual':>8} "
        f"{'R_ex0':>8} {'± std':>7} {'Val Loss':>10} {'Bayes':>8} {'Excess':>8}")
    log(f"  {'─'*76}")

    cond_order = sorted(ENTROPY_LEVELS.keys(), key=lambda k: ENTROPY_LEVELS[k])
    entropy_vals = []
    r_ex0_vals = []

    for cond in cond_order:
        if cond not in by_cond:
            continue
        runs = by_cond[cond]
        r_vals = [r["final_R_ex0"] for r in runs]
        vl_vals = [r["final_val_loss"] for r in runs]
        h_actual = runs[0]["actual_entropy_bits"]
        h_target = runs[0]["target_entropy_bits"]
        bayes = runs[0]["bayes_optimal_nats"]
        excess = [r["excess_loss_nats"] for r in runs]

        mean_r = np.mean(r_vals)
        std_r = np.std(r_vals, ddof=1) if len(r_vals) > 1 else 0.0
        mean_vl = np.mean(vl_vals)
        mean_excess = np.mean(excess)

        entropy_vals.append(h_actual)
        r_ex0_vals.append(mean_r)

        log(f"  {cond:<8} {h_target:>8.1f} {h_actual:>8.3f} "
            f"{mean_r:>8.4f} {std_r:>7.4f} {mean_vl:>10.4f} "
            f"{bayes:>8.4f} {mean_excess:>+8.4f}")

    # Correlation and monotonicity
    if len(entropy_vals) >= 3:
        log(f"\n  ENTROPY → R_ex0 RELATIONSHIP:")

        # Pearson correlation
        r_pearson, p_pearson = scipy_stats.pearsonr(entropy_vals, r_ex0_vals)
        log(f"    Pearson r = {r_pearson:.3f} (p = {p_pearson:.4f})")

        # Spearman rank correlation (tests monotonicity)
        r_spearman, p_spearman = scipy_stats.spearmanr(entropy_vals, r_ex0_vals)
        log(f"    Spearman ρ = {r_spearman:.3f} (p = {p_spearman:.4f})")

        # Check monotonicity
        diffs = np.diff(r_ex0_vals)
        monotonic = all(d < 0 for d in diffs) or all(d > 0 for d in diffs)
        direction = "decreasing" if all(d < 0 for d in diffs) else \
                    "increasing" if all(d > 0 for d in diffs) else "non-monotonic"
        log(f"    R_ex0 trend: {direction} with entropy")
        log(f"    Monotonic: {'YES' if monotonic else 'NO'}")

        if r_pearson < -0.5:
            log(f"    → Higher entropy is associated with deeper hourglass")
            log(f"      (consistent with vocab sweep, free of confounds)")
        elif r_pearson > 0.5:
            log(f"    → Higher entropy is associated with shallower hourglass")
            log(f"      (opposite to vocab sweep — confound may explain original)")
        else:
            log(f"    → Weak or no relationship between entropy and hourglass depth")

    # Per-condition profiles
    log(f"\n  FINAL PROFILES (mean σ₁):")
    for cond in cond_order:
        if cond not in by_cond:
            continue
        profiles = [r["final_profile"] for r in by_cond[cond]]
        mean_prof = np.mean(profiles, axis=0)
        prof_str = "[" + ", ".join(f"{v:.2f}" for v in mean_prof) + "]"
        log(f"  {cond} (H={ENTROPY_LEVELS[cond]:.0f}): {prof_str}")

    # Excess loss check — are models actually learning the task?
    log(f"\n  CONVERGENCE CHECK (excess loss over Bayes optimum):")
    for cond in cond_order:
        if cond not in by_cond:
            continue
        runs = by_cond[cond]
        excess = [r["excess_loss_nats"] for r in runs]
        mean_ex = np.mean(excess)
        log(f"  {cond}: excess = {mean_ex:+.4f} nats "
            f"({'converged' if mean_ex < 0.5 else 'still learning'})")


# ═══════════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════════

log(f"{'='*70}")
log("B3: SYNTHETIC ENTROPY MANIPULATION")
log(f"{'='*70}")
log(f"Architecture: {MODEL_CFG['n_layers']}L, d={MODEL_CFG['d_model']}, "
    f"V={VOCAB_SIZE}, seq={MODEL_CFG['seq_len']}")
log(f"Markov order: {MARKOV_ORDER}")
log(f"Entropy levels: {list(ENTROPY_LEVELS.values())} bits/token")
log(f"Seeds: {N_SEEDS}, Quick: {QUICK_TEST}")
if DEVICE == "cuda":
    log(f"GPU: {torch.cuda.get_device_name()}")
    log(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

seeds = list(range(N_SEEDS))
if QUICK_TEST:
    seeds = [0]
    log("*** QUICK TEST MODE: 2k steps, 1 seed ***")

cond_order = sorted(ENTROPY_LEVELS.keys(), key=lambda k: ENTROPY_LEVELS[k])
total_runs = len(cond_order) * len(seeds)
log(f"Total runs: {total_runs}")

all_results = []
progress = 0

for cond_name in cond_order:
    target_h = ENTROPY_LEVELS[cond_name]
    log(f"\n{'='*70}")
    log(f"CONDITION: {cond_name} (target H = {target_h:.1f} bits/token)")
    log(f"{'='*70}")

    # Generate data for this entropy level (shared across seeds)
    train_tokens, val_tokens, T, actual_h = prepare_data(target_h)

    for seed in seeds:
        fname = f"{cond_name}_seed{seed}.json"
        fpath = os.path.join(RESULTS_DIR, fname)
        if SKIP_EXISTING and os.path.exists(fpath):
            log(f"\n  SKIP: {fname} already exists, loading...")
            with open(fpath) as f:
                all_results.append(json.load(f))
            progress += 1
            continue

        try:
            result = run_single(cond_name, target_h, seed,
                                train_tokens, val_tokens, actual_h, RESULTS_DIR)
            all_results.append(result)
            progress += 1
            log(f"  Progress: {progress}/{total_runs}")
        except Exception as e:
            log(f"\n  ERROR: {cond_name}/seed{seed}: {e}")
            import traceback
            traceback.print_exc()
            progress += 1
            continue

    # Free data between conditions
    del train_tokens, val_tokens, T
    gc.collect()

if len(all_results) >= 2:
    try:
        analyze_results(all_results)
    except ImportError:
        log("  (scipy not available — skipping correlation analysis)")
        # Basic analysis without scipy
        log(f"\n  SUMMARY:")
        for r in sorted(all_results, key=lambda x: x["target_entropy_bits"]):
            log(f"  {r['condition']} H={r['actual_entropy_bits']:.2f} "
                f"R_ex0={r['final_R_ex0']:.4f} val={r['final_val_loss']:.4f}")

# Save summary
summary = []
for r in all_results:
    summary.append({k: v for k, v in r.items() if k != "history"})
summary_path = os.path.join(RESULTS_DIR, "b3_entropy_summary.json")
os.makedirs(RESULTS_DIR, exist_ok=True)
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
log(f"\nSummary saved: {summary_path}")
log("DONE.")
