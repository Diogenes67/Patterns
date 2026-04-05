"""
C1: Closed-Loop Profile Control
=================================
Tests whether the hourglass σ₁ profile is functionally coupled to
optimisation — not just a spectral fingerprint that tags along.

Design: train models under different forced σ₁ profile targets using a
differentiable spectral penalty. If forcing a non-hourglass profile hurts
performance, the hourglass is functionally relevant. If it doesn't, the
hourglass is epiphenomenal.

Target profiles (4 conditions):
  natural    — no penalty, free to develop whatever profile emerges
  flat       — σ₁ ≈ 1.0 everywhere, suppress all layer specialisation
  inverted   — middle expansive, edges restrained (opposite of hourglass)
  deepened   — exaggerated hourglass: very restrained middle, very expansive edges

Scale ladder:
  small  — 12L, d=512  (~63M params, same as B1/B2/B3)
  medium — 24L, d=1024 (~350M params)

The penalty uses a DIFFERENTIABLE σ₁ estimate: we run a short power iteration
through the layer's Jacobian (via torch.func.jvp) WITHOUT detaching, so the
gradient of the profile penalty flows back through the model weights. This is
more expensive than the measurement-only version in B1-B3, so we run it every
PENALTY_EVERY steps with fewer probes.

Full (non-differentiable) profiling for logging happens every PROFILE_EVERY
steps as before.

Jupyter usage: paste into Colab A100 / RunPod H200 cell, run.
Set QUICK_TEST = True for fast validation (2k steps, 1 seed, small scale only).
"""

# ── Force working directory (RunPod fix) ──
import os
for _d in ["/workspace", "/root", "/tmp"]:
    if os.path.isdir(_d):
        os.chdir(_d)
        break
os.makedirs("results/c1_profile_control", exist_ok=True)
print(f"Working directory: {os.getcwd()}")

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
RESULTS_DIR = "results/c1_profile_control"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED_BASE = 42
VOCAB_SIZE = 50257

# Scale ladder
SCALES = {
    "small": {
        "n_layers": 12, "d_model": 512, "n_heads": 8, "d_ff": 2048,
        "seq_len": 128, "batch_size": 16, "n_steps": 10000,
        "lr": 3e-4, "warmup_steps": 500,
    },
    "medium": {
        "n_layers": 24, "d_model": 1024, "n_heads": 16, "d_ff": 4096,
        "seq_len": 128, "batch_size": 8, "n_steps": 20000,
        "lr": 2e-4, "warmup_steps": 1000,
    },
}

RUN_SCALES = None       # None = all; or ["small"] or ["medium"]
RUN_PROFILES = None     # None = all; or ["natural", "flat"]

# ── Differentiable penalty settings ──
PENALTY_EVERY = 50          # compute penalty every N training steps
PENALTY_N_INPUTS = 3        # fewer inputs than measurement (speed)
PENALTY_PROBE_DIM = 16      # fewer probes than measurement (speed)
PENALTY_PI_ITERS = 5        # fewer iterations (still converges for penalty)
PENALTY_LAMBDA = 1.0        # penalty weight (scaled by schedule below)
PENALTY_WARMUP = 500        # ramp penalty from 0 to PENALTY_LAMBDA over this many steps
PENALTY_RAMP_START = 1000   # don't apply penalty until model has learned basics

# ── Full measurement settings (logging only, same as B1-B3) ──
PROBE_DIM = 32
PI_ITERS = 15
N_PROFILE_INPUTS = 25
PROFILE_EVERY = 1000


def log(msg):
    print(msg)
    sys.stdout.flush()


# ═══════════════════════════════════════════════════════════════
# TARGET PROFILES
# ═══════════════════════════════════════════════════════════════

def make_target_profile(name, n_layers):
    """Generate target σ₁ values for each layer (0 to n_layers-1).

    Returns a tensor of shape (n_layers,) with target σ₁ per layer,
    or None for 'natural' (no penalty).
    """
    if name == "natural":
        return None

    # Normalised depth: 0.0 = first layer, 1.0 = last layer
    depth = torch.linspace(0, 1, n_layers)

    if name == "flat":
        # All layers σ₁ ≈ 1.0 — no specialisation
        target = torch.ones(n_layers)

    elif name == "inverted":
        # Opposite of hourglass: middle expansive, edges restrained
        # Middle peaks at σ₁ ≈ 2.5, edges at σ₁ ≈ 1.0
        # Using a Gaussian bump centred at depth=0.5
        target = 1.0 + 1.5 * torch.exp(-((depth - 0.5) ** 2) / (2 * 0.15 ** 2))

    elif name == "deepened":
        # Exaggerated hourglass: very expansive edges, very restrained middle
        # Edges at σ₁ ≈ 3.0, middle at σ₁ ≈ 0.8
        # Using an inverted Gaussian
        target = 3.0 - 2.2 * torch.exp(-((depth - 0.5) ** 2) / (2 * 0.15 ** 2))

    else:
        raise ValueError(f"Unknown target profile: {name}")

    return target


PROFILE_CONDITIONS = {
    "natural": {
        "description": "No penalty — natural profile emerges freely (baseline)",
    },
    "flat": {
        "description": "Force flat σ₁ ≈ 1.0 everywhere — suppress all specialisation",
    },
    "inverted": {
        "description": "Force inverted profile — middle expansive, edges restrained",
    },
    "deepened": {
        "description": "Force exaggerated hourglass — very deep middle, expansive edges",
    },
}


# ═══════════════════════════════════════════════════════════════
# MODEL (same architecture as B1/B2/B3, scales up cleanly)
# ═══════════════════════════════════════════════════════════════

class TransformerBlock(nn.Module):
    """Pre-norm transformer block."""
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


class C1Transformer(nn.Module):
    def __init__(self, cfg, vocab_size=VOCAB_SIZE):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.seq_len = cfg["seq_len"]
        self.n_layers = cfg["n_layers"]
        d = cfg["d_model"]

        self.tok_emb = nn.Embedding(vocab_size, d)
        self.pos_emb = nn.Embedding(self.seq_len, d)
        self.drop = nn.Dropout(0.1)
        self.blocks = nn.ModuleList([
            TransformerBlock(d, cfg["n_heads"], cfg["d_ff"])
            for _ in range(self.n_layers)
        ])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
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
# DIFFERENTIABLE σ₁ PENALTY
# ═══════════════════════════════════════════════════════════════

def differentiable_sigma1_profile(model, n_inputs=PENALTY_N_INPUTS,
                                    probe_dim=PENALTY_PROBE_DIM,
                                    n_iters=PENALTY_PI_ITERS):
    """Compute σ₁ per layer WITH gradients flowing back through the model.

    This is the key innovation for C1: we keep the computation graph alive
    so the penalty gradient can steer the weights. More expensive than the
    detached measurement version, but we use fewer probes/iterations.

    Returns a tensor of shape (n_layers,) — the estimated σ₁ per layer.
    The tensor is on the computation graph and can be used in a loss.
    """
    from torch.func import jvp as func_jvp

    layers = list(model.blocks)
    n_layers = len(layers)
    seq_len = model.seq_len
    vocab_size = model.vocab_size

    # We accumulate σ₁ estimates across inputs, then average
    sigma1_accum = torch.zeros(n_layers, device=DEVICE)

    for inp_idx in range(n_inputs):
        torch.manual_seed(SEED_BASE + inp_idx * 7777)
        input_ids = torch.randint(0, vocab_size, (1, seq_len), device=DEVICE)

        # Forward pass to get layer inputs (keep gradients)
        layer_inputs = []
        x = model.drop(model.tok_emb(input_ids) + model.pos_emb(
            torch.arange(seq_len, device=DEVICE).unsqueeze(0)))

        for i, block in enumerate(layers):
            layer_inputs.append(x)
            x = block(x)

        # For each layer, estimate σ₁ via power iteration
        for layer_idx in range(n_layers):
            layer_input = layer_inputs[layer_idx]
            layer = layers[layer_idx]

            # Initialise random probe vector
            torch.manual_seed(SEED_BASE + layer_idx * 111)
            v = torch.randn_like(layer_input)
            v = v / (v.flatten().norm() + 1e-12)

            # Power iteration — keep on computation graph
            for _ in range(n_iters):
                # Compute Jv via JVP (differentiable)
                _, jv = func_jvp(
                    lambda inp, _l=layer: _l(inp),
                    (layer_input,),
                    (v,)
                )
                sigma = jv.flatten().norm()
                v = jv / (sigma + 1e-12)

            sigma1_accum[layer_idx] += sigma

    # Average across inputs
    sigma1_profile = sigma1_accum / n_inputs
    return sigma1_profile


def compute_profile_penalty(model, target_profile, step,
                             penalty_lambda=PENALTY_LAMBDA):
    """Compute the differentiable penalty for deviating from target profile.

    Returns (penalty_loss, sigma1_profile_detached) where:
    - penalty_loss is a scalar tensor on the computation graph
    - sigma1_profile_detached is a numpy array for logging
    """
    if target_profile is None:
        return torch.tensor(0.0, device=DEVICE), None

    # Ramp the penalty: zero before PENALTY_RAMP_START, then linear warmup
    if step < PENALTY_RAMP_START:
        effective_lambda = 0.0
    elif step < PENALTY_RAMP_START + PENALTY_WARMUP:
        progress = (step - PENALTY_RAMP_START) / PENALTY_WARMUP
        effective_lambda = penalty_lambda * progress
    else:
        effective_lambda = penalty_lambda

    if effective_lambda == 0.0:
        return torch.tensor(0.0, device=DEVICE), None

    # Compute current profile (differentiable)
    sigma1_profile = differentiable_sigma1_profile(model)

    # Target profile (detached, it's the fixed target)
    target = target_profile.to(DEVICE)

    # L2 penalty on log-space deviations (log-space because σ₁ is multiplicative)
    # log(σ₁ / target) penalises proportional deviations equally
    log_ratio = torch.log(sigma1_profile + 1e-6) - torch.log(target + 1e-6)
    penalty = effective_lambda * (log_ratio ** 2).mean()

    profile_np = sigma1_profile.detach().cpu().numpy()
    return penalty, profile_np


# ═══════════════════════════════════════════════════════════════
# NON-DIFFERENTIABLE σ₁ MEASUREMENT (same as B1-B3, for logging)
# ═══════════════════════════════════════════════════════════════

def autograd_sigma1_profile(model, n_inputs=N_PROFILE_INPUTS, probe_dim=PROBE_DIM,
                             n_iters=PI_ITERS):
    """Standard measurement-only σ₁ profile (detached, no gradients)."""
    model.eval()
    layers = list(model.blocks)
    n_layers = len(layers)
    seq_len = model.seq_len
    vocab_size = model.vocab_size

    all_profiles = []

    for inp_idx in range(n_inputs):
        torch.manual_seed(SEED_BASE + inp_idx * 1000)
        input_ids = torch.randint(0, vocab_size, (1, seq_len), device=DEVICE)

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
# DATA LOADING
# ═══════════════════════════════════════════════════════════════

def load_data(seq_len):
    from transformers import AutoTokenizer
    from datasets import load_dataset

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    log(f"Loading wikitext-103 (seq_len={seq_len})...")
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

    val_ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    val_tokens = []
    for t in val_ds["text"]:
        if len(t.strip()) > 50:
            toks = tokenizer(t, truncation=True, max_length=seq_len,
                             return_tensors="pt").input_ids[0]
            if len(toks) == seq_len:
                val_tokens.append(toks)
    log(f"  Val: {len(val_tokens)} sequences")

    return train_tokens, val_tokens


# ═══════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════

def causal_mask(seq_len, device):
    return torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()


def train_step(model, input_ids):
    seq_len = input_ids.shape[1]
    attn_mask = causal_mask(seq_len, DEVICE)
    logits = model(input_ids, attn_mask=attn_mask)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, model.vocab_size), shift_labels.view(-1))


def eval_val_loss(model, val_tokens, batch_size):
    model.eval()
    total_loss = 0
    total_count = 0
    n_batches = min(30, len(val_tokens) // batch_size)
    with torch.no_grad():
        for b in range(n_batches):
            batch = torch.stack([
                val_tokens[(b * batch_size + i) % len(val_tokens)]
                for i in range(batch_size)
            ]).to(DEVICE)
            loss = train_step(model, batch)
            total_loss += loss.item() * batch_size
            total_count += batch_size
    model.train()
    return total_loss / total_count if total_count > 0 else float('inf')


def get_lr(step, cfg):
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * step / cfg["warmup_steps"]
    progress = (step - cfg["warmup_steps"]) / (cfg["n_steps"] - cfg["warmup_steps"])
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * progress))


# ═══════════════════════════════════════════════════════════════
# SINGLE RUN
# ═══════════════════════════════════════════════════════════════

def run_single(scale_name, profile_name, seed, train_tokens, val_tokens, outdir):
    cfg = SCALES[scale_name].copy()
    if QUICK_TEST:
        cfg["n_steps"] = 2000

    n_layers = cfg["n_layers"]
    target_profile = make_target_profile(profile_name, n_layers)

    log(f"\n{'='*60}")
    log(f"  {scale_name} / {profile_name} | seed {seed}")
    log(f"  {PROFILE_CONDITIONS[profile_name]['description']}")
    log(f"  {n_layers}L, d={cfg['d_model']}, {cfg['n_steps']} steps")
    if target_profile is not None:
        log(f"  Target σ₁: [{', '.join(f'{v:.2f}' for v in target_profile)}]")
    log(f"{'='*60}")

    torch.manual_seed(SEED_BASE + seed * 1000)
    np.random.seed(SEED_BASE + seed * 1000)

    model = C1Transformer(cfg).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  Parameters: {n_params / 1e6:.1f}M")

    # Profile at init
    log("  Profiling at init...")
    init_profile, _ = autograd_sigma1_profile(model, n_inputs=10)
    init_R = compute_R(init_profile)
    init_R_ex0 = compute_R_ex0(init_profile)
    log(f"  Init: R={init_R:.4f} R_ex0={init_R_ex0:.4f}")
    log(f"    profile: {[f'{s:.2f}' for s in init_profile]}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                                   weight_decay=0.1, betas=(0.9, 0.95))

    model.train()
    data_idx = 0
    t0 = time.time()
    history = {"step": [], "train_loss": [], "val_loss": [],
               "penalty_loss": [], "total_loss": [],
               "R": [], "R_ex0": [], "lr": []}
    penalty_profiles = {}  # step → penalty σ₁ snapshot
    profile_history = {"init": {"profile": init_profile.tolist(),
                                 "R": init_R, "R_ex0": init_R_ex0}}

    for step in range(1, cfg["n_steps"] + 1):
        lr = get_lr(step, cfg)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        batch = torch.stack([
            train_tokens[(data_idx + i) % len(train_tokens)]
            for i in range(cfg["batch_size"])
        ]).to(DEVICE)
        data_idx += cfg["batch_size"]

        # Task loss
        task_loss = train_step(model, batch)

        # Profile penalty (every PENALTY_EVERY steps)
        penalty_loss = torch.tensor(0.0, device=DEVICE)
        pen_profile = None
        if target_profile is not None and step % PENALTY_EVERY == 0:
            penalty_loss, pen_profile = compute_profile_penalty(
                model, target_profile, step)
            if pen_profile is not None:
                penalty_profiles[step] = pen_profile.tolist()

        total_loss = task_loss + penalty_loss

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Full measurement profile (logging)
        if step % PROFILE_EVERY == 0 or step == cfg["n_steps"]:
            val_loss = eval_val_loss(model, val_tokens, cfg["batch_size"])
            log(f"  Profiling at step {step}...")
            profile, per_input = autograd_sigma1_profile(model, n_inputs=N_PROFILE_INPUTS)
            R = compute_R(profile)
            R_ex0 = compute_R_ex0(profile)
            elapsed = time.time() - t0

            history["step"].append(step)
            history["train_loss"].append(task_loss.item())
            history["val_loss"].append(val_loss)
            history["penalty_loss"].append(penalty_loss.item())
            history["total_loss"].append(total_loss.item())
            history["R"].append(R)
            history["R_ex0"].append(R_ex0)
            history["lr"].append(lr)
            profile_history[step] = {
                "profile": profile.tolist(),
                "R": R, "R_ex0": R_ex0,
            }

            pen_str = f" pen={penalty_loss.item():.4f}" if target_profile is not None else ""
            log(f"  step {step:6d} | task={task_loss.item():.4f} val={val_loss:.4f}"
                f"{pen_str} R={R:.4f} R_ex0={R_ex0:.4f} [{elapsed:.0f}s]")
            log(f"    profile: {[f'{s:.2f}' for s in profile]}")

        elif step % 500 == 0:
            elapsed = time.time() - t0
            rate = step / elapsed
            eta = (cfg["n_steps"] - step) / rate
            pen_str = f" pen={penalty_loss.item():.4f}" if penalty_loss.item() > 0 else ""
            log(f"  step {step:6d} | loss={task_loss.item():.4f}{pen_str} "
                f"lr={lr:.2e} [{elapsed:.0f}s, ~{eta:.0f}s left]")

    # Final summary
    final_profile = profile_history[cfg["n_steps"]]["profile"]
    final_R = profile_history[cfg["n_steps"]]["R"]
    final_val = history["val_loss"][-1]
    final_R_ex0 = compute_R_ex0(np.array(final_profile))

    result = {
        "scale": scale_name,
        "profile_target": profile_name,
        "seed": seed,
        "n_layers": n_layers,
        "d_model": cfg["d_model"],
        "n_params": n_params,
        "n_steps": cfg["n_steps"],
        "target_sigma1": target_profile.tolist() if target_profile is not None else None,
        "init_R": init_R,
        "init_R_ex0": init_R_ex0,
        "init_profile": init_profile.tolist(),
        "final_R": final_R,
        "final_R_ex0": final_R_ex0,
        "final_profile": final_profile,
        "final_val_loss": final_val,
        "final_task_loss": history["train_loss"][-1],
        "final_penalty_loss": history["penalty_loss"][-1],
        "is_hourglass_ex0": final_R_ex0 < 0.80,
        "penalty_lambda": PENALTY_LAMBDA,
        "penalty_every": PENALTY_EVERY,
        "penalty_profiles": penalty_profiles,
        "profile_history": profile_history,
        "history": history,
        "time_s": round(time.time() - t0),
    }

    fname = f"{scale_name}_{profile_name}_seed{seed}.json"
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, fname), "w") as f:
        json.dump(result, f, indent=2)
    log(f"  Saved: {fname}")
    log(f"  RESULT: {scale_name}/{profile_name} R_ex0={final_R_ex0:.4f} "
        f"({'HOURGLASS' if final_R_ex0 < 0.80 else 'NO hourglass'}) "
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
    from collections import defaultdict

    log(f"\n{'='*70}")
    log("C1 CLOSED-LOOP PROFILE CONTROL ANALYSIS")
    log(f"{'='*70}")

    # Group by scale
    by_scale = defaultdict(list)
    for r in all_results:
        by_scale[r["scale"]].append(r)

    for scale_name in ["small", "medium"]:
        results = by_scale.get(scale_name, [])
        if not results:
            continue

        n_layers = results[0]["n_layers"]
        d_model = results[0]["d_model"]
        n_params = results[0]["n_params"]

        log(f"\n  SCALE: {scale_name} ({n_layers}L, d={d_model}, {n_params/1e6:.1f}M)")
        log(f"  {'─'*60}")

        by_profile = defaultdict(list)
        for r in results:
            by_profile[r["profile_target"]].append(r)

        n_seeds = max(len(v) for v in by_profile.values())

        # Per-run table
        log(f"\n  ALL RUNS:")
        log(f"  {'Profile':<12} {'Seed':>4} {'R_ex0':>7} {'HG?':>4} "
            f"{'Val Loss':>10} {'Pen Loss':>10}")
        log(f"  {'─'*55}")
        for r in sorted(results, key=lambda x: (x["profile_target"], x.get("seed", 0))):
            hg = "Y" if r["final_R_ex0"] < 0.80 else "N"
            log(f"  {r['profile_target']:<12} {r.get('seed',0):>4} "
                f"{r['final_R_ex0']:>7.4f} {hg:>4} "
                f"{r['final_val_loss']:>10.4f} {r['final_penalty_loss']:>10.4f}")

        # Aggregated
        log(f"\n  AGGREGATED (n={n_seeds} seeds):")
        log(f"  {'Profile':<12} {'R_ex0':>10} {'± std':>7} {'HG?':>4} "
            f"{'Val Loss':>12} {'Δ val':>8}")
        log(f"  {'─'*60}")

        profile_order = ["natural", "flat", "inverted", "deepened"]
        cond_stats = {}
        natural_val = None

        for prof in profile_order:
            runs = by_profile.get(prof, [])
            if not runs:
                continue
            r_vals = [r["final_R_ex0"] for r in runs]
            vl_vals = [r["final_val_loss"] for r in runs]
            mean_r = np.mean(r_vals)
            std_r = np.std(r_vals, ddof=1) if len(r_vals) > 1 else 0.0
            mean_vl = np.mean(vl_vals)
            std_vl = np.std(vl_vals, ddof=1) if len(vl_vals) > 1 else 0.0
            cond_stats[prof] = (mean_r, std_r, mean_vl, std_vl, r_vals, vl_vals)

            if prof == "natural":
                natural_val = mean_vl

            delta_vl = f"{mean_vl - natural_val:+.4f}" if natural_val is not None else "—"
            hg = "Y" if mean_r < 0.80 else "N"
            log(f"  {prof:<12} {mean_r:>10.4f} {std_r:>7.4f} {hg:>4} "
                f"{mean_vl:>8.4f}±{std_vl:.4f} {delta_vl:>8}")

        # Key question: does forcing non-hourglass hurt val_loss?
        log(f"\n  KEY QUESTION: Does the profile matter for performance?")
        for prof in ["flat", "inverted"]:
            if prof not in cond_stats or "natural" not in cond_stats:
                continue
            nat_vl = cond_stats["natural"][2]
            prof_vl = cond_stats[prof][2]
            delta = prof_vl - nat_vl
            nat_r = cond_stats["natural"][0]
            prof_r = cond_stats[prof][0]

            log(f"    {prof} vs natural:")
            log(f"      R_ex0: {prof_r:.3f} vs {nat_r:.3f}")
            log(f"      Val loss: {prof_vl:.4f} vs {nat_vl:.4f} (Δ={delta:+.4f})")
            if delta > 0:
                log(f"      → Forcing {prof} profile HURTS performance by {delta:.4f} nats")
            else:
                log(f"      → Forcing {prof} profile does NOT hurt (or helps) performance")

            # Cohen's d on val loss
            if len(cond_stats[prof][5]) > 1 and len(cond_stats["natural"][5]) > 1:
                pooled = np.sqrt((cond_stats[prof][3]**2 + cond_stats["natural"][3]**2) / 2)
                if pooled > 0:
                    d = abs(delta) / pooled
                    log(f"      Cohen's d (val loss) = {d:.2f}")

        # Did the penalty actually control the profile?
        log(f"\n  PROFILE CONTROL EFFECTIVENESS:")
        for prof in profile_order:
            if prof == "natural" or prof not in by_profile:
                continue
            runs = by_profile[prof]
            target = make_target_profile(prof, n_layers)
            if target is None:
                continue

            # Compare final profile to target
            final_profiles = [np.array(r["final_profile"]) for r in runs]
            mean_final = np.mean(final_profiles, axis=0)
            target_np = target.numpy()

            # Exclude layer 0 (embedding-dominated)
            mse = np.mean((mean_final[1:] - target_np[1:]) ** 2)
            corr = np.corrcoef(mean_final[1:], target_np[1:])[0, 1]

            log(f"    {prof}:")
            log(f"      Target:  [{', '.join(f'{v:.2f}' for v in target_np)}]")
            log(f"      Actual:  [{', '.join(f'{v:.2f}' for v in mean_final)}]")
            log(f"      MSE (ex L0) = {mse:.4f}, Correlation = {corr:.3f}")

        # Final profiles visualisation
        log(f"\n  FINAL PROFILES (L0-L{n_layers-1}, mean σ₁):")
        for prof in profile_order:
            runs = by_profile.get(prof, [])
            if not runs:
                continue
            profiles = [r["final_profile"] for r in runs]
            mean_prof = np.mean(profiles, axis=0)
            prof_str = "[" + ", ".join(f"{v:.2f}" for v in mean_prof) + "]"
            log(f"  {prof:<12}: {prof_str}")

    log(f"\n{'='*70}")
    log("C1 ANALYSIS COMPLETE")
    log(f"{'='*70}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    log(f"C1: Closed-Loop Profile Control")
    log(f"Device: {DEVICE}")
    if DEVICE == "cuda":
        log(f"  GPU: {torch.cuda.get_device_name(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory
        log(f"  Memory: {mem / 1e9:.1f} GB")
    log(f"Seeds: {N_SEEDS}, Quick: {QUICK_TEST}")

    # Determine which scales and profiles to run
    scales_to_run = list(SCALES.keys()) if RUN_SCALES is None else RUN_SCALES
    profiles_to_run = list(PROFILE_CONDITIONS.keys()) if RUN_PROFILES is None else RUN_PROFILES

    if QUICK_TEST:
        scales_to_run = ["small"]
        log(f"  QUICK_TEST: running small scale only")

    total_runs = len(scales_to_run) * len(profiles_to_run) * N_SEEDS
    log(f"Scales: {scales_to_run}")
    log(f"Profiles: {profiles_to_run}")
    log(f"Total runs: {total_runs}")

    # Show target profiles
    for prof_name in profiles_to_run:
        for scale_name in scales_to_run:
            n_layers = SCALES[scale_name]["n_layers"]
            target = make_target_profile(prof_name, n_layers)
            if target is not None:
                log(f"  Target {prof_name} ({n_layers}L): "
                    f"[{', '.join(f'{v:.2f}' for v in target)}]")

    data_cache = {}
    all_results = []
    completed = 0

    for scale_name in scales_to_run:
        cfg = SCALES[scale_name]
        seq_len = cfg["seq_len"]

        # Load data (cached by seq_len)
        if seq_len not in data_cache:
            data_cache[seq_len] = load_data(seq_len)
        train_tokens, val_tokens = data_cache[seq_len]

        for prof_name in profiles_to_run:
            for seed in range(N_SEEDS):
                outdir = RESULTS_DIR
                fname = f"{scale_name}_{prof_name}_seed{seed}.json"
                fpath = os.path.join(outdir, fname)

                if SKIP_EXISTING and os.path.exists(fpath):
                    log(f"\n  SKIP: {fname} already exists")
                    try:
                        with open(fpath) as f:
                            all_results.append(json.load(f))
                        completed += 1
                    except Exception:
                        pass
                    continue

                result = run_single(scale_name, prof_name, seed,
                                   train_tokens, val_tokens, outdir)
                all_results.append(result)
                completed += 1
                log(f"\n  Progress: {completed}/{total_runs} runs complete")

    if all_results:
        analyze_results(all_results)
    else:
        log("No results to analyze!")

    log(f"\nC1 complete. Results in {RESULTS_DIR}/")
