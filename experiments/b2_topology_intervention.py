"""
B2: Topology Intervention
=========================
Tests whether the hourglass requires information compression through
middle layers by varying the skip/bypass topology.

All conditions use AR training (causal mask + next-token loss).
Only the skip-connection wiring changes.

Conditions (ordered by bypass capacity):
  no_residual:    No skip connections at all. Every bit of information must
                  pass through every layer's nonlinearity.
  baseline:       Standard residual stream (same as B1 AR).
  gated_middle:   Layers 4-8 have learnable gates on the residual connection.
                  Model can choose how much bypass to allow at the middle.
  highway:        Baseline + one extra skip from L2 output → L9 input.
                  Explicit bypass around the middle 6 layers.
  multi_highway:  Baseline + three skips: L1→L7, L3→L9, L5→L11.
                  Multiple middle-bypassing paths.
  unet_skip:      Baseline + symmetric encoder-decoder skips:
                  L1→L10, L2→L9, L3→L8. Information flows around the middle
                  in both directions, like a U-Net.

Prediction: more bypass → weaker hourglass (higher R_ex0).
  no_residual: hourglass unclear (may not train well)
  baseline:    strong hourglass (R_ex0 ≈ 0.57 from B1)
  gated:       depends on learned gate values
  highway:     weaker hourglass (bypass relieves compression pressure)
  multi_highway: weakest hourglass (maximum bypass)
  unet_skip:   weak hourglass (symmetric bypass)

Architecture: same 12L pre-norm transformer as B1 (~50-64M params).
Measurement: autograd JVP σ₁ (same protocol as B1).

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
# CONFIG
# ═══════════════════════════════════════════════════════════════

QUICK_TEST = False
N_SEEDS = 3
SKIP_EXISTING = True
RUN_CONDITIONS = None       # None = all 4; or list like ["highway", "gated_middle"]
RESULTS_DIR = "results/b2_topology"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED_BASE = 42
VOCAB_SIZE = 50257

MODEL_CFG = {
    "n_layers": 12, "d_model": 512, "n_heads": 8, "d_ff": 2048,
    "seq_len": 128, "batch_size": 16, "n_steps": 10000,
    "lr": 3e-4, "warmup_steps": 500,
}

PROBE_DIM = 32
PI_ITERS = 15
N_PROFILE_INPUTS = 25
PROFILE_EVERY = 1000
MASK_PROB = 0.15


def log(msg):
    print(msg)
    sys.stdout.flush()


# ═══════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════

class B2Block(nn.Module):
    """Pre-norm transformer block with configurable residual connection.

    residual_scale controls the residual:
      - 1.0 (default): standard residual  x = x + F(x)
      - 0.0: no residual                  x = F(x)
      - nn.Parameter: learnable gate      x = sigmoid(gate)*x + F(x)
    """
    def __init__(self, d_model, n_heads, d_ff, residual_scale=None):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        # Residual configuration
        self._gate_param = None
        if residual_scale is None or residual_scale == 1.0:
            self._residual_mode = "standard"
        elif residual_scale == 0.0:
            self._residual_mode = "none"
        elif isinstance(residual_scale, nn.Parameter):
            self._residual_mode = "gated"
            self._gate_param = residual_scale
        else:
            self._residual_mode = "fixed"
            self.register_buffer('_fixed_scale', torch.tensor(float(residual_scale)))

    def forward(self, x, attn_mask=None):
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask)

        if self._residual_mode == "none":
            x2 = attn_out
        elif self._residual_mode == "gated":
            s = torch.sigmoid(self._gate_param)
            x2 = s * x + attn_out
        elif self._residual_mode == "fixed":
            x2 = self._fixed_scale * x + attn_out
        else:
            x2 = x + attn_out

        h = self.ln2(x2)
        mlp_out = self.mlp(h)

        if self._residual_mode == "none":
            return mlp_out
        elif self._residual_mode == "gated":
            s = torch.sigmoid(self._gate_param)
            return s * x2 + mlp_out
        elif self._residual_mode == "fixed":
            return self._fixed_scale * x2 + mlp_out
        else:
            return x2 + mlp_out


class B2Transformer(nn.Module):
    """Transformer with configurable skip topology.

    topology options:
      "baseline":       standard residual stream
      "no_residual":    no skip connections at all
      "gated_middle":   layers 4-8 have learnable residual gates
      "highway":        baseline + extra skip from L2 → L9
      "multi_highway":  baseline + skips L1→L7, L3→L9, L5→L11
      "unet_skip":      baseline + symmetric skips L1↔L10, L2↔L9, L3↔L8
    """
    def __init__(self, cfg=None, topology="baseline"):
        super().__init__()
        cfg = cfg or MODEL_CFG
        self.cfg = cfg
        self.topology = topology
        d = cfg["d_model"]
        n_layers = cfg["n_layers"]

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d)
        self.pos_emb = nn.Embedding(cfg["seq_len"], d)
        self.drop = nn.Dropout(0.1)

        # Build blocks with topology-specific residual settings
        blocks = []
        self.gate_params = nn.ParameterList()

        for i in range(n_layers):
            if topology == "no_residual":
                block = B2Block(d, cfg["n_heads"], cfg["d_ff"], residual_scale=0.0)
            elif topology == "gated_middle" and 4 <= i <= 8:
                # Init gate param so sigmoid(3.0) ≈ 0.95 (starts near baseline)
                gate = nn.Parameter(torch.tensor(3.0))
                self.gate_params.append(gate)
                block = B2Block(d, cfg["n_heads"], cfg["d_ff"], residual_scale=gate)
            else:
                block = B2Block(d, cfg["n_heads"], cfg["d_ff"])  # standard
            blocks.append(block)

        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB_SIZE, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

        # Skip projections (init to zero so skips start inert)
        if topology == "highway":
            self.highway_proj = nn.Linear(d, d, bias=False)
            nn.init.zeros_(self.highway_proj.weight)

        if topology == "multi_highway":
            # Three skips: L1→L7, L3→L9, L5→L11
            self.mh_projs = nn.ModuleDict({
                "1_7": nn.Linear(d, d, bias=False),
                "3_9": nn.Linear(d, d, bias=False),
                "5_11": nn.Linear(d, d, bias=False),
            })
            for proj in self.mh_projs.values():
                nn.init.zeros_(proj.weight)

        if topology == "unet_skip":
            # Symmetric skips: L1→L10, L2→L9, L3→L8
            self.unet_projs = nn.ModuleDict({
                "1_10": nn.Linear(d, d, bias=False),
                "2_9": nn.Linear(d, d, bias=False),
                "3_8": nn.Linear(d, d, bias=False),
            })
            for proj in self.unet_projs.values():
                nn.init.zeros_(proj.weight)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            # Don't reinit skip projections (already set to zeros)
            skip_projs = set()
            if hasattr(self, 'highway_proj'):
                skip_projs.add(self.highway_proj)
            if hasattr(self, 'mh_projs'):
                skip_projs.update(self.mh_projs.values())
            if hasattr(self, 'unet_projs'):
                skip_projs.update(self.unet_projs.values())
            if module in skip_projs:
                return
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

        if self.topology in ("highway", "multi_highway", "unet_skip"):
            layer_outputs = {}  # layer_idx -> output (before next block)
            for i, block in enumerate(self.blocks):
                # Inject skip connections BEFORE the block processes
                if self.topology == "highway":
                    if i == 9 and 2 in layer_outputs:
                        x = x + self.highway_proj(layer_outputs[2])

                elif self.topology == "multi_highway":
                    if i == 7 and 1 in layer_outputs:
                        x = x + self.mh_projs["1_7"](layer_outputs[1])
                    if i == 9 and 3 in layer_outputs:
                        x = x + self.mh_projs["3_9"](layer_outputs[3])
                    if i == 11 and 5 in layer_outputs:
                        x = x + self.mh_projs["5_11"](layer_outputs[5])

                elif self.topology == "unet_skip":
                    if i == 8 and 3 in layer_outputs:
                        x = x + self.unet_projs["3_8"](layer_outputs[3])
                    if i == 9 and 2 in layer_outputs:
                        x = x + self.unet_projs["2_9"](layer_outputs[2])
                    if i == 10 and 1 in layer_outputs:
                        x = x + self.unet_projs["1_10"](layer_outputs[1])

                # Save output BEFORE block for skip sources
                if self.topology == "highway" and i == 2:
                    layer_outputs[2] = x.clone()
                elif self.topology == "multi_highway" and i in (1, 3, 5):
                    layer_outputs[i] = x.clone()
                elif self.topology == "unet_skip" and i in (1, 2, 3):
                    layer_outputs[i] = x.clone()

                x = block(x, attn_mask=attn_mask)
        else:
            # baseline, no_residual, gated_middle all just loop normally
            for block in self.blocks:
                x = block(x, attn_mask=attn_mask)

        x = self.ln_f(x)
        return self.head(x)

    def get_gate_values(self):
        """Return current gate values (for gated_middle topology)."""
        if self.topology != "gated_middle":
            return None
        return [float(torch.sigmoid(g).item()) for g in self.gate_params]


# ═══════════════════════════════════════════════════════════════
# CONDITIONS
# ═══════════════════════════════════════════════════════════════

CONDITIONS = {
    "baseline": {
        "topology": "baseline",
        "description": "Standard residual stream (same as B1 AR)",
    },
    "no_residual": {
        "topology": "no_residual",
        "description": "No skip connections — pure sequential transformation",
    },
    "gated_middle": {
        "topology": "gated_middle",
        "description": "Learnable gates on residual at layers 4-8",
    },
    "highway": {
        "topology": "highway",
        "description": "Baseline + L2→L9 skip (bypasses middle 6 layers)",
    },
    "multi_highway": {
        "topology": "multi_highway",
        "description": "Baseline + 3 skips: L1→L7, L3→L9, L5→L11",
    },
    "unet_skip": {
        "topology": "unet_skip",
        "description": "Baseline + symmetric skips: L1→L10, L2→L9, L3→L8",
    },
}


# ═══════════════════════════════════════════════════════════════
# AUTOGRAD σ₁ MEASUREMENT (same as B1)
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

        # Capture layer inputs via hooks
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
# DATA LOADING (same as B1)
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
# TRAINING
# ═══════════════════════════════════════════════════════════════

def causal_mask(seq_len, device):
    return torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()


def train_step(model, input_ids, cfg):
    """AR training step (causal mask + next-token loss)."""
    seq_len = cfg["seq_len"]
    attn_mask = causal_mask(seq_len, DEVICE)
    logits = model(input_ids, attn_mask=attn_mask)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, VOCAB_SIZE), shift_labels.view(-1))


def eval_val_loss(model, val_tokens, cfg):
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
            loss = train_step(model, batch, cfg)
            total_loss += loss.item() * bs
            total_count += bs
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

def run_single(condition, seed, train_tokens, val_tokens, outdir):
    cfg = MODEL_CFG.copy()
    if QUICK_TEST:
        cfg["n_steps"] = 2000

    topology = CONDITIONS[condition]["topology"]

    log(f"\n{'='*60}")
    log(f"  {condition} | seed {seed} | topology={topology}")
    log(f"  {CONDITIONS[condition]['description']}")
    log(f"  {cfg['n_layers']}L, d={cfg['d_model']}, {cfg['n_steps']} steps")
    log(f"{'='*60}")

    torch.manual_seed(SEED_BASE + seed * 1000)
    np.random.seed(SEED_BASE + seed * 1000)

    model = B2Transformer(cfg, topology=topology).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"  Parameters: {n_params / 1e6:.1f}M")

    if topology == "gated_middle":
        gates = model.get_gate_values()
        log(f"  Init gates (L4-L8): {[f'{g:.3f}' for g in gates]}")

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
               "R": [], "R_ex0": [], "lr": []}
    gate_history = {}  # step -> gate values (for gated_middle)
    profile_history = {"init": {"profile": init_profile.tolist(),
                                 "R": init_R, "R_ex0": init_R_ex0}}

    if topology == "gated_middle":
        gate_history["init"] = model.get_gate_values()

    for step in range(1, cfg["n_steps"] + 1):
        lr = get_lr(step, cfg)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        batch = torch.stack([
            train_tokens[(data_idx + i) % len(train_tokens)]
            for i in range(cfg["batch_size"])
        ]).to(DEVICE)
        data_idx += cfg["batch_size"]

        loss = train_step(model, batch, cfg)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % PROFILE_EVERY == 0 or step == cfg["n_steps"]:
            val_loss = eval_val_loss(model, val_tokens, cfg)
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
                "R": R, "R_ex0": R_ex0,
            }

            gate_str = ""
            if topology == "gated_middle":
                gates = model.get_gate_values()
                gate_history[step] = gates
                gate_str = f" gates=[{', '.join(f'{g:.2f}' for g in gates)}]"

            log(f"  step {step:6d} | train={loss.item():.4f} val={val_loss:.4f} "
                f"R={R:.4f} R_ex0={R_ex0:.4f}{gate_str} [{elapsed:.0f}s]")
            log(f"    profile: {[f'{s:.2f}' for s in profile]}")

        elif step % 500 == 0:
            elapsed = time.time() - t0
            rate = step / elapsed
            eta = (cfg["n_steps"] - step) / rate
            gate_str = ""
            if topology == "gated_middle":
                gates = model.get_gate_values()
                gate_str = f" gates=[{', '.join(f'{g:.2f}' for g in gates)}]"
            log(f"  step {step:6d} | loss={loss.item():.4f} lr={lr:.2e}{gate_str} "
                f"[{elapsed:.0f}s, ~{eta:.0f}s left]")

    # Final summary
    final_profile = profile_history[cfg["n_steps"]]["profile"]
    final_R = profile_history[cfg["n_steps"]]["R"]
    final_val = history["val_loss"][-1]
    final_R_ex0 = compute_R_ex0(np.array(final_profile))

    result = {
        "condition": condition,
        "topology": topology,
        "seed": seed,
        "n_params": n_params,
        "n_layers": cfg["n_layers"],
        "d_model": cfg["d_model"],
        "n_steps": cfg["n_steps"],
        "init_R": init_R,
        "init_R_ex0": init_R_ex0,
        "init_profile": init_profile.tolist(),
        "final_R": final_R,
        "final_R_ex0": final_R_ex0,
        "final_profile": final_profile,
        "final_val_loss": final_val,
        "is_hourglass_ex0": final_R_ex0 < 0.80,
        "profile_history": profile_history,
        "history": history,
        "time_s": round(time.time() - t0),
    }

    if topology == "gated_middle":
        result["gate_history"] = gate_history
        result["final_gates"] = model.get_gate_values()

    if topology == "highway":
        hw_norm = float(model.highway_proj.weight.norm().item())
        result["highway_weight_norm"] = hw_norm
        log(f"  Highway projection weight norm: {hw_norm:.4f}")

    if topology == "multi_highway":
        norms = {k: float(p.weight.norm().item()) for k, p in model.mh_projs.items()}
        result["skip_weight_norms"] = norms
        log(f"  Multi-highway weight norms: {norms}")

    if topology == "unet_skip":
        norms = {k: float(p.weight.norm().item()) for k, p in model.unet_projs.items()}
        result["skip_weight_norms"] = norms
        log(f"  U-Net skip weight norms: {norms}")

    fname = f"{condition}_seed{seed}.json"
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, fname), "w") as f:
        json.dump(result, f, indent=2)
    log(f"  Saved: {fname}")
    log(f"  RESULT: {condition} R_ex0={final_R_ex0:.4f} "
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
    log("B2 TOPOLOGY INTERVENTION ANALYSIS")
    log(f"{'='*70}")

    by_cond = defaultdict(list)
    for r in all_results:
        by_cond[r["condition"]].append(r)

    n_seeds = max(len(v) for v in by_cond.values())
    multi_seed = n_seeds > 1

    # Per-run table
    log(f"\n  ALL RUNS:")
    log(f"  {'Condition':<16} {'Seed':>4} {'R_ex0':>7} {'HG?':>4} {'Val Loss':>10}")
    log(f"  {'─'*50}")
    for r in sorted(all_results, key=lambda x: (x["condition"], x.get("seed", 0))):
        r_ex0 = r.get("final_R_ex0", r["final_R"])
        hg = "Y" if r_ex0 < 0.80 else "N"
        log(f"  {r['condition']:<16} {r.get('seed',0):>4} "
            f"{r_ex0:>7.4f} {hg:>4} {r['final_val_loss']:>10.4f}")

    # Aggregated
    log(f"\n  AGGREGATED (n={n_seeds} seeds):")
    log(f"  {'Condition':<16} {'R_ex0 mean':>10} {'± std':>7} {'HG?':>4} {'Val Loss':>12}")
    log(f"  {'─'*55}")

    cond_order = ["no_residual", "baseline", "gated_middle", "highway",
                   "multi_highway", "unet_skip"]
    cond_stats = {}
    for cond in cond_order:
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
        log(f"  {cond:<16} {mean_r:>10.4f} {std_r:>7.4f} "
            f"{hg:>4} {mean_vl:>8.4f}±{std_vl:.4f}")

    # Dose-response: bypass capacity vs R_ex0
    log(f"\n  DOSE-RESPONSE (bypass capacity → R_ex0):")
    log(f"  Prediction: more bypass → higher R_ex0 (weaker hourglass)")
    for cond in cond_order:
        if cond not in cond_stats:
            continue
        m, s, _ = cond_stats[cond]
        bypass_label = {"no_residual": "NONE", "baseline": "STANDARD",
                        "gated_middle": "LEARNED", "highway": "EXTRA",
                        "multi_highway": "MULTI", "unet_skip": "UNET"}[cond]
        bar = "█" * int(m * 20)
        log(f"    {cond:<16} [{bypass_label:<10}] R_ex0={m:.3f}±{s:.3f}  {bar}")

    # Pairwise comparisons
    log(f"\n  KEY COMPARISONS:")
    def compare(c1, c2, label):
        if c1 not in cond_stats or c2 not in cond_stats:
            return
        m1, s1, v1 = cond_stats[c1]
        m2, s2, v2 = cond_stats[c2]
        delta = m2 - m1
        line = f"  {c1} → {c2}: {m1:.3f} → {m2:.3f} (Δ={delta:+.3f})"
        if multi_seed and len(v1) > 1 and len(v2) > 1:
            pooled = np.sqrt((s1**2 + s2**2) / 2) if (s1 + s2) > 0 else 1e-9
            d = abs(delta) / pooled
            line += f"  d={d:.1f}"
        log(line)
        log(f"    → {label}")

    compare("baseline", "no_residual", "Effect of removing all skip connections")
    compare("baseline", "gated_middle", "Effect of learnable gates")
    compare("baseline", "highway", "Effect of adding 1 middle bypass")
    compare("baseline", "multi_highway", "Effect of adding 3 middle bypasses")
    compare("baseline", "unet_skip", "Effect of symmetric U-Net skips")
    compare("highway", "multi_highway", "Dose-response: 1 vs 3 bypasses")

    # Gate analysis
    log(f"\n  GATE VALUES (gated_middle, layers 4-8):")
    for r in sorted(by_cond.get("gated_middle", []), key=lambda x: x.get("seed", 0)):
        if "final_gates" in r:
            gates = r["final_gates"]
            log(f"    seed {r.get('seed',0)}: [{', '.join(f'{g:.3f}' for g in gates)}]")
            if np.mean(gates) < 0.5:
                log(f"      → Model CLOSED middle gates (prefers compression)")
            elif np.mean(gates) > 0.9:
                log(f"      → Model KEPT gates open (prefers bypass)")
            else:
                log(f"      → Model partially closed gates")

    # Skip weight analysis
    log(f"\n  SKIP CONNECTION USAGE (weight norms):")
    for cond_name in ["highway", "multi_highway", "unet_skip"]:
        if cond_name not in by_cond:
            continue
        log(f"  {cond_name}:")
        for r in sorted(by_cond[cond_name], key=lambda x: x.get("seed", 0)):
            if "highway_weight_norm" in r:
                norm = r["highway_weight_norm"]
                log(f"    seed {r.get('seed',0)}: L2→L9 = {norm:.4f} "
                    f"({'ACTIVE' if norm > 0.1 else 'UNUSED'})")
            elif "skip_weight_norms" in r:
                norms = r["skip_weight_norms"]
                parts = [f"{k}={v:.3f}" for k, v in norms.items()]
                log(f"    seed {r.get('seed',0)}: {', '.join(parts)}")

    # Final profiles
    log(f"\n  FINAL PROFILES (L0-L11, mean σ₁):")
    for cond in cond_order:
        if cond not in by_cond:
            continue
        profiles = [r["final_profile"] for r in by_cond[cond]]
        mean_prof = np.mean(profiles, axis=0)
        prof_str = "[" + ", ".join(f"{v:.2f}" for v in mean_prof) + "]"
        log(f"  {cond:<16}: {prof_str}")

    # Training dynamics
    log(f"\n  R_ex0 THROUGH TRAINING{'  (mean across seeds)' if multi_seed else ''}:")
    for cond in cond_order:
        if cond not in by_cond:
            continue
        runs = by_cond[cond]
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
            if step_vals:
                mean_v = np.mean(step_vals)
                if multi_seed and len(step_vals) > 1:
                    std_v = np.std(step_vals, ddof=1)
                    vals.append(f"{mean_v:.3f}±{std_v:.2f}")
                else:
                    vals.append(f"{mean_v:.3f}")
            else:
                vals.append("?")
        log(f"  {cond:<16}: {' → '.join(vals)}")


# ═══════════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════════

log(f"{'='*70}")
log("B2: TOPOLOGY INTERVENTION EXPERIMENT")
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

if len(all_results) >= 2:
    analyze_results(all_results)

summary = []
for r in all_results:
    summary.append({k: v for k, v in r.items()
                    if k not in ("history",)})
summary_path = os.path.join(RESULTS_DIR, "b2_summary.json")
os.makedirs(RESULTS_DIR, exist_ok=True)
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
log(f"\nSummary saved: {summary_path}")
log("DONE.")
