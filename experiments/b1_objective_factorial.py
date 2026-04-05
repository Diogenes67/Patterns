"""
B1: Objective Factorial (v2 — fixed)
=====================================
Disentangles whether the hourglass is driven by the causal MASK
or the next-token LOSS (or both).

Design — 3 conditions + Prefix-LM:
  AR:         causal mask + next-token loss (standard GPT)
  Causal_MLM: causal mask + masked-token loss (disentangles loss from mask)
  MLM:        bidirectional mask + masked-token loss (standard BERT)
  Prefix_LM:  prefix bidir + suffix causal, next-token on suffix

Bidir_NT (bidirectional + next-token) is dropped because it's degenerate:
the model can see the next token directly, making the task trivially solvable.

Architecture: 12-layer pre-norm transformer, d=512, 8 heads (~50M params).
12 layers gives 4-layer thirds, enough depth for meaningful hourglass shape.
Also computes R_ex0 (R excluding layer 0) to handle embedding-layer dominance.

Measurement: autograd JVP σ₁ (gold-standard from Stage A).
Profiles measured every 1000 training steps through training.

Jupyter usage: paste into Colab A100 cell, run.
Set QUICK_TEST = True for fast validation (2k steps, 1 seed).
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
# CONFIG — edit these
# ═══════════════════════════════════════════════════════════════

QUICK_TEST = False          # True = 2k steps, 1 seed
N_SEEDS = 3                 # 1 for pilot, 3 for full
SKIP_EXISTING = True        # skip runs where output JSON already exists
RUN_CONDITIONS = None       # None = all 4; or list like ["AR", "MLM"]
RESULTS_DIR = "results/b1_factorial"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED_BASE = 42
VOCAB_SIZE = 50257  # GPT-2 tokenizer

# Single architecture: 12 layers, ~50M params
MODEL_CFG = {
    "n_layers": 12, "d_model": 512, "n_heads": 8, "d_ff": 2048,
    "seq_len": 128, "batch_size": 16, "n_steps": 10000,
    "lr": 3e-4, "warmup_steps": 500,
}

# Autograd measurement settings (v2: token-local J_tt^T J_tt)
PROBE_DIM = 16
PI_ITERS = 50
TOKEN_POS = 5
N_PROFILE_INPUTS = 10       # was 25 — 10 inputs sufficient for stable mean
PROFILE_EVERY = 2000        # was 1000 — halve measurement frequency
MASK_PROB = 0.15


def log(msg):
    print(msg)
    sys.stdout.flush()


# ═══════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════

class TransformerBlock(nn.Module):
    """Pre-norm transformer block. Attention mask is passed in, not baked in."""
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


class B1Transformer(nn.Module):
    """Vanilla transformer for B1 factorial.

    The attention mask and loss function are determined at forward() time,
    not baked into the architecture. All 5 conditions use this same model.
    """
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
        self.head.weight = self.tok_emb.weight  # weight tying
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
# ATTENTION MASKS
# ═══════════════════════════════════════════════════════════════

def causal_mask(seq_len, device):
    """Standard causal mask: each token attends only to earlier tokens."""
    return torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()


def prefix_mask(seq_len, device, prefix_frac=0.5):
    """Prefix-LM mask: first prefix_frac bidirectional, rest causal."""
    mask = torch.zeros(seq_len, seq_len, device=device)
    prefix_len = int(seq_len * prefix_frac)
    # Suffix tokens can't attend to future suffix tokens
    for i in range(prefix_len, seq_len):
        for j in range(i + 1, seq_len):
            mask[i, j] = 1.0
    return mask.bool()


def no_mask():
    """Bidirectional — no mask needed."""
    return None


# ═══════════════════════════════════════════════════════════════
# LOSS FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def next_token_loss(logits, input_ids, mask_positions=None):
    """Standard AR loss: predict next token from current."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    if mask_positions is not None:
        # Only compute loss where mask_positions is True (for prefix-LM)
        shift_mask = mask_positions[:, 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, VOCAB_SIZE),
            shift_labels.view(-1),
            reduction='none'
        )
        loss = (loss * shift_mask.view(-1).float()).sum() / (shift_mask.sum() + 1e-8)
        return loss
    return F.cross_entropy(
        shift_logits.view(-1, VOCAB_SIZE),
        shift_labels.view(-1)
    )


def masked_token_loss(logits, input_ids, labels, mask_positions):
    """MLM loss: predict original tokens at masked positions."""
    masked_logits = logits[mask_positions]
    masked_labels = labels[mask_positions]
    return F.cross_entropy(masked_logits, masked_labels)


def apply_mlm_masking(input_ids):
    """Apply BERT-style masking. Returns masked_ids, labels, mask_positions."""
    labels = input_ids.clone()
    masked_ids = input_ids.clone()
    prob_matrix = torch.full(input_ids.shape, MASK_PROB, device=input_ids.device)
    mask = torch.bernoulli(prob_matrix).bool()
    labels[~mask] = -100

    # 80% replace with mask token (use eos as mask)
    mask_token_id = 50256  # GPT-2 eos
    replace_mask = torch.bernoulli(
        torch.full(input_ids.shape, 0.8, device=input_ids.device)).bool() & mask
    masked_ids[replace_mask] = mask_token_id

    # 10% random
    random_mask = torch.bernoulli(
        torch.full(input_ids.shape, 0.5, device=input_ids.device)).bool() & mask & ~replace_mask
    masked_ids[random_mask] = torch.randint(VOCAB_SIZE, input_ids.shape, device=input_ids.device)[random_mask]

    return masked_ids, labels, mask


# ═══════════════════════════════════════════════════════════════
# CONDITIONS
# ═══════════════════════════════════════════════════════════════

# Each condition defines: mask_fn, loss_fn, description
# The model is identical for all conditions.

CONDITIONS = {
    "AR": {
        "mask": "causal",
        "loss": "next_token",
        "description": "Autoregressive: causal mask + next-token loss",
    },
    "MLM": {
        "mask": "bidir",
        "loss": "masked_token",
        "description": "Masked LM: bidirectional + masked-token loss",
    },
    "Causal_MLM": {
        "mask": "causal",
        "loss": "masked_token",
        "description": "Causal MLM: causal mask + masked-token loss",
    },
    "Prefix_LM": {
        "mask": "prefix",
        "loss": "next_token_suffix",
        "description": "Prefix-LM: prefix bidir + suffix causal, next-token on suffix",
    },
}
# NOTE: Bidir_NT (bidirectional + next-token) is excluded because it's degenerate.
# The model can see the next token directly, making val_loss → 0 trivially.


# ═══════════════════════════════════════════════════════════════
# AUTOGRAD σ₁ MEASUREMENT (from Stage A)
# ═══════════════════════════════════════════════════════════════

def make_token_local_fn(layer, clean_hidden, token_pos, extra_kwargs=None):
    """Return f: R^d → R^d that maps x_t → y_t through the layer.
    Only position_embeddings (RoPE cos/sin) passed through — other kwargs
    like attention_mask/causal_mask dropped to avoid shape mismatches.
    """
    safe_kwargs = {}
    if extra_kwargs:
        for k in ("position_embeddings",):
            if k in extra_kwargs:
                safe_kwargs[k] = extra_kwargs[k]

    def f(x_t):
        h = clean_hidden.clone()
        h[0, token_pos, :] = x_t
        if safe_kwargs:
            out = layer(h, **safe_kwargs)
        else:
            out = layer(h)
        if isinstance(out, tuple):
            out = out[0]
        return out[0, token_pos, :]
    return f


def estimate_sigma1_token_local(f, x_t_clean, d, n_probes=PROBE_DIM,
                                 n_iters=PI_ITERS):
    """Power iteration on J_tt^T J_tt via JVP + VJP on the same f."""
    best_sigma1 = 0.0
    for probe_idx in range(n_probes):
        v = torch.randn(d, device=x_t_clean.device, dtype=torch.float32)
        v = v / (v.norm() + 1e-12)
        sigma = 0.0
        for it in range(n_iters):
            _, w = torch.func.jvp(f, (x_t_clean.detach(),), (v,))
            w = w.detach()
            _, vjp_fn = torch.func.vjp(f, x_t_clean.detach())
            u = vjp_fn(w)[0].detach().float()
            sigma_sq = u.norm().item()
            sigma = np.sqrt(max(sigma_sq, 0))
            if sigma_sq > 1e-20:
                v = u / (u.norm() + 1e-12)
            else:
                break
        best_sigma1 = max(best_sigma1, sigma)
    return best_sigma1


def autograd_sigma1_profile(model, n_inputs=N_PROFILE_INPUTS, probe_dim=PROBE_DIM,
                             n_iters=PI_ITERS):
    """Measure per-layer σ₁(J_tt) using token-local JVP+VJP power iteration.

    Returns mean profile and per-input profiles.
    """
    model.eval()
    layers = list(model.blocks)
    n_layers = len(layers)
    seq_len = model.cfg["seq_len"]

    all_profiles = []

    for inp_idx in range(n_inputs):
        torch.manual_seed(SEED_BASE + inp_idx * 1000)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, seq_len), device=DEVICE)

        # Capture layer inputs via hooks
        captured = [None] * n_layers
        captured_kwargs = [None] * n_layers
        hooks = []
        for idx, layer in enumerate(layers):
            def make_hook(i):
                def hook_fn(module, args, kwargs):
                    inp = args[0] if isinstance(args, tuple) else args
                    captured[i] = inp.detach().clone().float()
                    kw = {}
                    for k, v in kwargs.items():
                        if isinstance(v, torch.Tensor):
                            kw[k] = v.detach().clone()
                        else:
                            kw[k] = v
                    captured_kwargs[i] = kw
                    return args, kwargs
                return hook_fn
            hooks.append(layer.register_forward_pre_hook(make_hook(idx), with_kwargs=True))

        with torch.no_grad():
            model(input_ids)

        for h in hooks:
            h.remove()

        # Token-local σ₁ estimation for each layer
        profile = []
        for layer_idx in range(n_layers):
            layer_input = captured[layer_idx]
            if layer_input is None:
                profile.append(0.0)
                continue

            layer_mod = layers[layer_idx]
            d = layer_input.shape[-1]
            tp = min(TOKEN_POS, layer_input.shape[1] - 1)

            try:
                kw = captured_kwargs[layer_idx] if captured_kwargs[layer_idx] else None
                f = make_token_local_fn(layer_mod, layer_input, tp, extra_kwargs=kw)
                x_t = layer_input[0, tp, :].detach().clone().float()
                sigma1 = estimate_sigma1_token_local(f, x_t, d, n_probes=probe_dim,
                                                      n_iters=n_iters)
            except Exception as e:
                log(f"    Layer {layer_idx} σ₁ failed: {e}")
                sigma1 = 0.0

            profile.append(sigma1)

        all_profiles.append(profile)

    mean_profile = np.mean(all_profiles, axis=0)
    model.train()
    return mean_profile, all_profiles


def compute_R(profile):
    """Mid/edge ratio using thirds."""
    n = len(profile)
    t1, t2 = n // 3, 2 * n // 3
    mid = np.mean(profile[t1:t2])
    edge = np.mean(np.concatenate([profile[:t1], profile[t2:]]))
    return float(mid / edge) if edge > 0 else float('inf')


def compute_R_ex0(profile):
    """R excluding layer 0 (which is dominated by embedding→block transition).
    This isolates the hourglass shape within the transformer blocks themselves."""
    p = np.array(profile[1:])  # skip L0
    n = len(p)
    if n < 3:
        return float('inf')
    t1, t2 = n // 3, 2 * n // 3
    mid = np.mean(p[t1:t2])
    edge = np.mean(np.concatenate([p[:t1], p[t2:]]))
    return float(mid / edge) if edge > 0 else float('inf')


# ═══════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════

def load_data(seq_len):
    from transformers import AutoTokenizer
    from datasets import load_dataset

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    log("Loading wikitext-103...")
    try:
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
        texts = [t for t in ds["text"] if len(t.strip()) > 100]
    except Exception:
        log("  Falling back to wikitext-2...")
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        texts = [t for t in ds["text"] if len(t.strip()) > 50]

    train_tokens = []
    for text in texts:
        if len(train_tokens) >= 20000:
            break
        toks = tokenizer(text, truncation=True, max_length=seq_len,
                         return_tensors="pt").input_ids[0]
        if len(toks) == seq_len:
            train_tokens.append(toks)
    log(f"  Train: {len(train_tokens)} sequences of length {seq_len}")

    # Validation
    val_ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    val_tokens = []
    for t in val_ds["text"]:
        if len(t.strip()) > 50:
            toks = tokenizer(t, truncation=True, max_length=seq_len,
                             return_tensors="pt").input_ids[0]
            if len(toks) == seq_len:
                val_tokens.append(toks)
    log(f"  Val: {len(val_tokens)} sequences")

    return train_tokens, val_tokens, tokenizer


# ═══════════════════════════════════════════════════════════════
# TRAINING STEP
# ═══════════════════════════════════════════════════════════════

def train_step(model, input_ids, condition, cfg):
    """One training step. Returns loss tensor."""
    seq_len = cfg["seq_len"]
    cond = CONDITIONS[condition]

    # Build attention mask
    if cond["mask"] == "causal":
        attn_mask = causal_mask(seq_len, DEVICE)
    elif cond["mask"] == "prefix":
        attn_mask = prefix_mask(seq_len, DEVICE)
    else:
        attn_mask = None

    # Forward + loss
    if cond["loss"] == "next_token":
        logits = model(input_ids, attn_mask=attn_mask)
        loss = next_token_loss(logits, input_ids)

    elif cond["loss"] == "masked_token":
        masked_ids, labels, mask_pos = apply_mlm_masking(input_ids)
        logits = model(masked_ids, attn_mask=attn_mask)
        loss = masked_token_loss(logits, input_ids, labels, mask_pos)

    elif cond["loss"] == "next_token_suffix":
        logits = model(input_ids, attn_mask=attn_mask)
        # Only compute next-token loss on the suffix (causal) portion
        prefix_len = seq_len // 2
        suffix_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        suffix_mask[:, prefix_len:] = True
        loss = next_token_loss(logits, input_ids, mask_positions=suffix_mask)

    return loss


def eval_val_loss(model, val_tokens, condition, cfg):
    """Compute validation loss."""
    model.eval()
    total_loss = 0
    total_count = 0
    bs = cfg["batch_size"]
    n_batches = min(30, len(val_tokens) // bs)

    with torch.no_grad():
        for b in range(n_batches):
            batch = torch.stack([
                val_tokens[(b * bs + i) % len(val_tokens)]
                for i in range(bs)
            ]).to(DEVICE)
            loss = train_step(model, batch, condition, cfg)
            total_loss += loss.item() * bs
            total_count += bs

    model.train()
    return total_loss / total_count if total_count > 0 else float('inf')


# ═══════════════════════════════════════════════════════════════
# LR SCHEDULE
# ═══════════════════════════════════════════════════════════════

def get_lr(step, cfg):
    """Linear warmup + cosine decay."""
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * step / cfg["warmup_steps"]
    progress = (step - cfg["warmup_steps"]) / (cfg["n_steps"] - cfg["warmup_steps"])
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * progress))


# ═══════════════════════════════════════════════════════════════
# SINGLE RUN
# ═══════════════════════════════════════════════════════════════

def run_single(condition, seed, train_tokens, val_tokens, outdir):
    cfg = MODEL_CFG.copy()
    if QUICK_TEST:
        cfg["n_steps"] = 2000

    log(f"\n{'='*60}")
    log(f"  {condition} | seed {seed}")
    log(f"  {CONDITIONS[condition]['description']}")
    log(f"  {cfg['n_layers']}L, d={cfg['d_model']}, {cfg['n_steps']} steps")
    log(f"{'='*60}")

    torch.manual_seed(SEED_BASE + seed * 1000)
    np.random.seed(SEED_BASE + seed * 1000)

    model = B1Transformer(cfg).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  Parameters: {n_params / 1e6:.1f}M")

    # Profile at init
    log("  Profiling at init...")
    init_profile, _ = autograd_sigma1_profile(model, n_inputs=10)
    init_R = compute_R(init_profile)
    init_R_ex0 = compute_R_ex0(init_profile)
    log(f"  Init: R={init_R:.4f} R_ex0={init_R_ex0:.4f}")
    log(f"    profile: {[f'{s:.2f}' for s in init_profile]}")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                   weight_decay=0.1, betas=(0.9, 0.95))

    model.train()
    data_idx = 0
    t0 = time.time()
    history = {"step": [], "train_loss": [], "val_loss": [], "R": [], "R_ex0": [], "lr": []}
    profile_history = {"init": {"profile": init_profile.tolist(), "R": init_R, "R_ex0": init_R_ex0}}

    for step in range(1, cfg["n_steps"] + 1):
        # LR schedule
        lr = get_lr(step, cfg)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        # Get batch
        batch = torch.stack([
            train_tokens[(data_idx + i) % len(train_tokens)]
            for i in range(cfg["batch_size"])
        ]).to(DEVICE)
        data_idx += cfg["batch_size"]

        # Forward + backward
        loss = train_step(model, batch, condition, cfg)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Logging + profiling
        if step % PROFILE_EVERY == 0 or step == cfg["n_steps"]:
            val_loss = eval_val_loss(model, val_tokens, condition, cfg)
            log(f"  Profiling at step {step}...")
            profile, per_input = autograd_sigma1_profile(model, n_inputs=N_PROFILE_INPUTS)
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
                "profile": profile.tolist(),
                "R": R,
                "R_ex0": R_ex0,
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

    # Final summary
    final_profile = profile_history[cfg["n_steps"]]["profile"]
    final_R = profile_history[cfg["n_steps"]]["R"]
    final_val = history["val_loss"][-1]

    final_R_ex0 = compute_R_ex0(np.array(final_profile))

    result = {
        "condition": condition,
        "seed": seed,
        "n_params": n_params,
        "n_layers": cfg["n_layers"],
        "d_model": cfg["d_model"],
        "n_steps": cfg["n_steps"],
        "mask_type": CONDITIONS[condition]["mask"],
        "loss_type": CONDITIONS[condition]["loss"],
        "init_R": init_R,
        "init_R_ex0": init_R_ex0,
        "init_profile": init_profile.tolist(),
        "final_R": final_R,
        "final_R_ex0": final_R_ex0,
        "final_profile": final_profile,
        "final_val_loss": final_val,
        "is_hourglass": final_R < 0.80,
        "is_hourglass_ex0": final_R_ex0 < 0.80,
        "profile_history": profile_history,
        "history": history,
        "time_s": round(time.time() - t0),
    }

    fname = f"{condition}_seed{seed}.json"
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, fname), "w") as f:
        json.dump(result, f, indent=2)
    log(f"  Saved: {fname}")
    log(f"  RESULT: {condition} R={final_R:.4f} R_ex0={final_R_ex0:.4f} "
        f"({'HOURGLASS' if final_R_ex0 < 0.80 else 'NO hourglass'} ex0) "
        f"val_loss={final_val:.4f}")

    del model, optimizer
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return result


# ═══════════════════════════════════════════════════════════════
# ANALYSIS
# ═══════════════════════════════════════════════════════════════

def analyze_results(all_results):
    log(f"\n{'='*70}")
    log("B1 FACTORIAL ANALYSIS")
    log(f"{'='*70}")

    # Group results by condition
    from collections import defaultdict
    by_cond = defaultdict(list)
    for r in all_results:
        by_cond[r["condition"]].append(r)

    n_seeds = max(len(v) for v in by_cond.values())
    multi_seed = n_seeds > 1

    # --- Per-run table ---
    log(f"\n  ALL RUNS:")
    log(f"  {'Condition':<14} {'Seed':>4} {'Mask':<8} {'Loss':<16} "
        f"{'R_ex0':>7} {'HG?':>4} {'Val Loss':>10}")
    log(f"  {'─'*74}")
    for r in sorted(all_results, key=lambda x: (x["condition"], x.get("seed", 0))):
        r_ex0 = r.get("final_R_ex0", r["final_R"])
        hg = "Y" if r_ex0 < 0.80 else "N"
        log(f"  {r['condition']:<14} {r.get('seed',0):>4} {r['mask_type']:<8} "
            f"{r['loss_type']:<16} {r_ex0:>7.4f} {hg:>4} "
            f"{r['final_val_loss']:>10.4f}")

    # --- Aggregated table (mean ± std) ---
    if multi_seed:
        log(f"\n  AGGREGATED (n={n_seeds} seeds):")
        log(f"  {'Condition':<14} {'Mask':<8} {'Loss':<16} "
            f"{'R_ex0 mean':>10} {'± std':>7} {'HG?':>4} {'Val Loss':>12}")
        log(f"  {'─'*80}")

    cond_stats = {}  # condition -> (mean_R_ex0, std_R_ex0)
    for cond in ["AR", "Causal_MLM", "MLM", "Prefix_LM"]:
        if cond not in by_cond:
            continue
        runs = by_cond[cond]
        r_vals = [r.get("final_R_ex0", r["final_R"]) for r in runs]
        vl_vals = [r["final_val_loss"] for r in runs]
        mean_r = np.mean(r_vals)
        std_r = np.std(r_vals, ddof=1) if len(r_vals) > 1 else 0.0
        mean_vl = np.mean(vl_vals)
        std_vl = np.std(vl_vals, ddof=1) if len(vl_vals) > 1 else 0.0
        cond_stats[cond] = (mean_r, std_r, r_vals)
        hg = "Y" if mean_r < 0.80 else "N"
        if multi_seed:
            log(f"  {cond:<14} {runs[0]['mask_type']:<8} "
                f"{runs[0]['loss_type']:<16} {mean_r:>10.4f} {std_r:>7.4f} "
                f"{hg:>4} {mean_vl:>8.4f}±{std_vl:.4f}")

    # --- Pairwise comparisons with effect sizes ---
    log(f"\n  KEY COMPARISONS (R_ex0, mean{'±std' if multi_seed else ''}):")

    def compare(c1, c2, label):
        if c1 not in cond_stats or c2 not in cond_stats:
            return
        m1, s1, v1 = cond_stats[c1]
        m2, s2, v2 = cond_stats[c2]
        delta = m1 - m2
        line = f"  {c1} vs {c2}: {m1:.3f} vs {m2:.3f} (Δ={delta:+.3f})"
        if multi_seed and len(v1) > 1 and len(v2) > 1:
            # Pooled std for Cohen's d
            pooled = np.sqrt((s1**2 + s2**2) / 2) if (s1 + s2) > 0 else 1e-9
            d = abs(delta) / pooled
            line += f"  d={d:.1f}"
        log(line)
        log(f"    → {label}")

    compare("AR", "MLM", "Total AR-MLM difference")
    compare("AR", "Causal_MLM", "Loss effect (same mask, different loss)")
    compare("Causal_MLM", "MLM", "Mask effect (same loss, different mask)")
    if "Prefix_LM" in cond_stats:
        m, s, _ = cond_stats["Prefix_LM"]
        log(f"  Prefix_LM: R_ex0={m:.3f}{'±'+f'{s:.3f}' if multi_seed else ''}")

    # --- Factorial decomposition ---
    if all(c in cond_stats for c in ["AR", "Causal_MLM", "MLM"]):
        ar_m = cond_stats["AR"][0]
        cm_m = cond_stats["Causal_MLM"][0]
        mlm_m = cond_stats["MLM"][0]
        total = mlm_m - ar_m
        mask_eff = mlm_m - cm_m
        loss_eff = cm_m - ar_m
        log(f"\n  FACTORIAL DECOMPOSITION:")
        log(f"    Total AR→MLM:       {total:+.3f}")
        log(f"    Mask effect:        {mask_eff:+.3f} ({100*mask_eff/total:.0f}%)" if total != 0 else "")
        log(f"    Loss effect:        {loss_eff:+.3f} ({100*loss_eff/total:.0f}%)" if total != 0 else "")

    # --- Training dynamics (one line per condition, averaged across seeds) ---
    log(f"\n  R_ex0 THROUGH TRAINING{'  (mean across seeds)' if multi_seed else ''}:")
    for cond in ["AR", "Causal_MLM", "MLM", "Prefix_LM"]:
        if cond not in by_cond:
            continue
        runs = by_cond[cond]
        # Collect all step keys across runs
        all_steps = set()
        for r in runs:
            all_steps.update(r["profile_history"].keys())
        steps = sorted(all_steps, key=lambda x: -1 if x == "init" else int(x))

        vals = []
        for s in steps:
            step_vals = []
            for r in runs:
                ph = r["profile_history"].get(s, {})
                if isinstance(ph, dict) and "R_ex0" in ph:
                    step_vals.append(ph["R_ex0"])
                elif isinstance(ph, dict) and "R" in ph:
                    step_vals.append(ph["R"])
            if step_vals:
                mean_v = np.mean(step_vals)
                if multi_seed and len(step_vals) > 1:
                    std_v = np.std(step_vals, ddof=1)
                    vals.append(f"{mean_v:.3f}±{std_v:.2f}")
                else:
                    vals.append(f"{mean_v:.3f}")
            else:
                vals.append("?")
        log(f"  {cond:<14}: {' → '.join(vals)}")

    # --- Final profiles (averaged) ---
    log(f"\n  FINAL PROFILES (L0-L11, mean σ₁):")
    for cond in ["AR", "Causal_MLM", "MLM", "Prefix_LM"]:
        if cond not in by_cond:
            continue
        profiles = [r["final_profile"] for r in by_cond[cond]]
        mean_prof = np.mean(profiles, axis=0)
        prof_str = "[" + ", ".join(f"{v:.2f}" for v in mean_prof) + "]"
        log(f"  {cond:<14}: {prof_str}")


# ═══════════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════════

log(f"{'='*70}")
log("B1: OBJECTIVE FACTORIAL EXPERIMENT")
log(f"{'='*70}")
if DEVICE == "cuda":
    log(f"GPU: {torch.cuda.get_device_name()}")
    log(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

conditions = RUN_CONDITIONS or list(CONDITIONS.keys())
seeds = list(range(N_SEEDS))

if QUICK_TEST:
    seeds = [0]
    log("*** QUICK TEST MODE: 2k steps, 1 seed ***")

total_runs = len(conditions) * len(seeds)
log(f"Conditions: {conditions}")
log(f"Seeds: {seeds}")
log(f"Architecture: {MODEL_CFG['n_layers']}L, d={MODEL_CFG['d_model']}, "
    f"{MODEL_CFG['n_steps']} steps {'(quick: 2k)' if QUICK_TEST else ''}")
log(f"Total runs: {total_runs}")

# Load data (shared across all runs)
train_tokens, val_tokens, tokenizer = load_data(MODEL_CFG["seq_len"])

all_results = []
for condition in conditions:
    for seed in seeds:
        fname = f"{condition}_seed{seed}.json"
        fpath = os.path.join(RESULTS_DIR, fname)
        if SKIP_EXISTING and os.path.exists(fpath):
            log(f"\n  SKIP: {fname} already exists, loading...")
            with open(fpath) as f:
                all_results.append(json.load(f))
            continue
        try:
            result = run_single(condition, seed,
                                train_tokens, val_tokens, RESULTS_DIR)
            all_results.append(result)
        except Exception as e:
            log(f"\n  ERROR: {condition}/seed{seed}: {e}")
            import traceback
            traceback.print_exc()
            continue

# Analysis
if len(all_results) >= 2:
    analyze_results(all_results)

# Save combined summary (lightweight — no per-input data)
summary = []
for r in all_results:
    summary.append({k: v for k, v in r.items()
                    if k not in ("history",)})
summary_path = os.path.join(RESULTS_DIR, "b1_summary.json")
os.makedirs(RESULTS_DIR, exist_ok=True)
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
log(f"\nSummary saved: {summary_path}")
log("DONE.")
