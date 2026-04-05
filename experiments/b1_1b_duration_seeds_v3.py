#!/usr/bin/env python3
"""
B1: 1.3B transformer training with per-layer token-local Jacobian σ₁ profiling.
v3 — FIXED seed isolation: explicit GPU cleanup between seeds, --seeds arg,
     non-silent profiling failures with CUDA memory logging.

Changes from v2:
  1. --seeds flag to run specific seeds (avoids shared-state bugs entirely)
  2. Aggressive GPU cleanup between seeds (del model, gc.collect, empty_cache, synchronize)
  3. GPU memory logging before/after each seed
  4. Profiling failure counting — aborts if >50% of layers fail
  5. compute_R_ex0 returns None for flat/degenerate profiles instead of 1.0

Architecture: 24 layers, d_model=2048, 16 heads, d_ff=8192 (~1.3B params)
Training: AR on C4, AdamW, cosine LR, bf16 mixed precision
Profiling: every 2000 steps, 5 inputs × 16 probes × 50 PI iters per layer
"""

import os
import sys
import gc
import json
import time
import math
import argparse
from pathlib import Path
from datetime import datetime
import itertools

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.amp import autocast

# Disable efficient/flash SDP — they don't support forward-mode AD (JVP)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Profiling constants (match D1 census)
N_INPUTS = 5        # validation sequences to average over
PROBE_DIM = 16      # random probe vectors per layer
PI_ITERS = 50       # power iteration steps
TOKEN_POS = 5       # token position to profile
PROFILE_INTERVAL = 2000

print(f"[INFO] GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

try:
    from datasets import load_dataset
except ImportError:
    print("[ERROR] datasets not found. pip install datasets")
    sys.exit(1)

try:
    from transformers import GPT2Tokenizer
except ImportError:
    print("[ERROR] transformers not found. pip install transformers")
    sys.exit(1)


# ============================================================================
# GPU Memory Helpers
# ============================================================================

def log_gpu_memory(tag=""):
    """Log current GPU memory usage."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        total = torch.cuda.get_device_properties(0).total_mem / 1e9 if hasattr(torch.cuda.get_device_properties(0), 'total_mem') else torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU {tag}] Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB, Total: {total:.1f} GB")
    else:
        print(f"[GPU {tag}] No CUDA device")


def cleanup_gpu():
    """Aggressively free GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        # Reset peak memory stats
        torch.cuda.reset_peak_memory_stats()
    gc.collect()


# ============================================================================
# Architecture (unchanged from v1)
# ============================================================================

class TransformerBlock(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask)
        x = x + self.dropout(attn_out)
        h = self.ln2(x)
        mlp_out = self.mlp(h)
        x = x + self.dropout(mlp_out)
        return x


class TransformerARLM(nn.Module):
    """1.3B autoregressive language model."""

    def __init__(self, vocab_size=50257, seq_len=256, d_model=2048,
                 n_layers=24, n_heads=16, d_ff=8192, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.d_model = d_model

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(seq_len, d_model)
        self.embed_dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.ln_final = nn.LayerNorm(d_model)
        self.output_proj = self.token_embed.weight  # weight tying

        causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        self.register_buffer("causal_mask", causal_mask)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        token_embeds = self.token_embed(input_ids)
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        pos_embeds = self.pos_embed(pos_ids)

        x = token_embeds + pos_embeds
        x = self.embed_dropout(x)

        attn_mask = self.causal_mask[:seq_len, :seq_len].to(device)
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)

        x = self.ln_final(x)
        logits = F.linear(x, self.output_proj)
        return logits

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================================
# Per-Layer Token-Local Jacobian σ₁ Profiling (D1 census methodology)
# ============================================================================

def make_token_local_fn(layer, clean_hidden, token_pos, attn_mask=None):
    """Return f: R^d → R^d mapping x_t → y_t through a single layer.

    Holds all other token positions fixed. The Jacobian J_tt = ∂y_t/∂x_t
    captures how the layer transforms information at position t.
    """
    def f(x_t):
        h = clean_hidden.clone()
        h[0, token_pos, :] = x_t
        out = layer(h, attn_mask=attn_mask)
        if isinstance(out, tuple):
            out = out[0]
        return out[0, token_pos, :]
    return f


def estimate_sigma1_token_local(f, x_t_clean, d, n_probes=PROBE_DIM, n_iters=PI_ITERS):
    """Power iteration on J_tt^T J_tt via JVP + VJP.

    Each iteration:
      1. w = J_tt v   (forward-mode AD)
      2. u = J_tt^T w (reverse-mode AD)
      3. σ₁² ≈ ||u||
      4. v = u / ||u||

    Returns best σ₁ estimate across all probes.
    """
    best_sigma1 = 0.0

    for probe_idx in range(n_probes):
        v = torch.randn(d, device=x_t_clean.device, dtype=torch.float32)
        v = v / (v.norm() + 1e-12)

        for it in range(n_iters):
            # JVP: w = J_tt v
            _, w = torch.func.jvp(f, (x_t_clean.detach(),), (v,))
            w = w.detach()

            # VJP: u = J_tt^T w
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


def compute_R_ex0(profile):
    """Mid-to-edge ratio excluding layer 0. R_ex0 < 0.80 → hourglass.

    Returns None if profile is degenerate (all zeros, all identical, or too short).
    """
    p = np.array(profile[1:])  # exclude layer 0
    n = len(p)
    if n < 3:
        return None
    # Check for degenerate profiles
    if np.all(p == 0):
        return None
    if np.std(p) < 1e-10:
        return None
    t1, t2 = n // 3, 2 * n // 3
    mid = np.mean(p[t1:t2])
    edge = np.mean(np.concatenate([p[:t1], p[t2:]]))
    if edge <= 0:
        return None
    return float(mid / edge)


def profile_model_sigma1(model, inputs, device, token_pos=TOKEN_POS):
    """Run per-layer token-local σ₁ profiler matching D1 census.

    For each layer, captures the hidden state entering that layer via hooks,
    builds f: R^d → R^d, and runs power iteration on J_tt.

    Returns dict with per_layer_sigma1, R_ex0, hourglass classification.
    Raises RuntimeError if profiling catastrophically fails.
    """
    model.eval()
    layers = list(model.blocks)
    n_layers = len(layers)
    all_profiles = []
    total_layer_failures = 0
    total_layer_attempts = 0

    for inp_idx, inp in enumerate(inputs):
        input_tensor = inp.unsqueeze(0).to(device) if inp.dim() == 1 else inp.to(device)
        if input_tensor.dim() == 1:
            input_tensor = input_tensor.unsqueeze(0)

        # Register hooks to capture each layer's input hidden state
        captured = [None] * n_layers
        hooks = []
        for idx, layer in enumerate(layers):
            def make_hook(i):
                def hook_fn(module, args):
                    inp_t = args[0] if isinstance(args, tuple) else args
                    if isinstance(inp_t, torch.Tensor):
                        captured[i] = inp_t.detach().clone().float()
                return hook_fn
            hooks.append(layer.register_forward_pre_hook(make_hook(idx)))

        # Forward pass to populate captures
        try:
            with torch.no_grad():
                model(input_tensor)
        except Exception as e:
            print(f"[PROFILE] Forward FAILED on input {inp_idx}: {e}")
            log_gpu_memory("profile-forward-fail")
            for h in hooks:
                h.remove()
            continue

        for h in hooks:
            h.remove()

        # Get causal mask for layer calls
        seq_len = input_tensor.shape[1]
        attn_mask = model.causal_mask[:seq_len, :seq_len].to(device)

        # Per-layer σ₁ estimation
        profile = []
        layer_failures = 0
        for layer_idx in range(n_layers):
            layer_input = captured[layer_idx]
            if layer_input is None:
                profile.append(0.0)
                layer_failures += 1
                total_layer_failures += 1
                total_layer_attempts += 1
                continue

            layer_mod = layers[layer_idx]
            d = layer_input.shape[-1]
            T = layer_input.shape[1]
            tp = min(token_pos, T - 1)

            total_layer_attempts += 1
            try:
                f = make_token_local_fn(layer_mod, layer_input, tp, attn_mask=attn_mask)
                x_t = layer_input[0, tp, :].detach().clone().float()
                sigma1 = estimate_sigma1_token_local(f, x_t, d)
                profile.append(sigma1)
            except Exception as e:
                print(f"[PROFILE] Layer {layer_idx} FAILED: {e}")
                log_gpu_memory(f"layer-{layer_idx}-fail")
                profile.append(0.0)
                layer_failures += 1
                total_layer_failures += 1

        # Abort this input if >50% of layers failed
        if layer_failures > n_layers * 0.5:
            print(f"[PROFILE] Input {inp_idx}: {layer_failures}/{n_layers} layers failed — SKIPPING")
            continue

        all_profiles.append(profile)
        print(f"[PROFILE] Input {inp_idx+1}/{len(inputs)}: "
              f"σ₁ range [{min(profile):.3f}, {max(profile):.3f}], "
              f"failures={layer_failures}/{n_layers}")

    # Check for catastrophic failure
    failure_rate = total_layer_failures / max(total_layer_attempts, 1)
    if not all_profiles:
        print(f"[PROFILE] ALL inputs failed! failure_rate={failure_rate:.2%}")
        log_gpu_memory("profile-catastrophic-fail")
        return {"R_ex0": None, "per_layer_sigma1": [], "hourglass": None,
                "profile_failed": True, "failure_rate": failure_rate}

    if failure_rate > 0.3:
        print(f"[PROFILE] WARNING: {failure_rate:.0%} of layer profiling attempts failed")
        log_gpu_memory("profile-high-failure")

    # Average across inputs
    mean_profile = np.mean(all_profiles, axis=0).tolist()
    R_ex0_val = compute_R_ex0(mean_profile)
    hourglass = R_ex0_val < 0.80 if R_ex0_val is not None else None

    print(f"[PROFILE] R_ex0={R_ex0_val}, hourglass={hourglass}, failure_rate={failure_rate:.2%}")
    print(f"[PROFILE] Per-layer σ₁: {[f'{s:.3f}' for s in mean_profile]}")

    return {
        "per_layer_sigma1": mean_profile,
        "R_ex0": R_ex0_val,
        "hourglass": hourglass,
        "all_profiles": all_profiles,
        "profile_failed": False,
        "failure_rate": failure_rate,
    }


# ============================================================================
# Data Loading
# ============================================================================

class C4StreamingDataset:
    """Streaming C4 dataset with tokenization. Restartable."""

    def __init__(self, tokenizer, seq_len=256, split="train", streaming=True):
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.split = split
        self.streaming = streaming

        print(f"[DATA] Loading C4 ({split})...")
        self.dataset = load_dataset(
            "allenai/c4", "en",
            split=split, streaming=streaming, trust_remote_code=True,
        )
        self.dataset_iter = iter(self.dataset)
        self.token_buffer = []

    def reset(self):
        """Reset the iterator for reuse."""
        self.dataset_iter = iter(self.dataset)
        self.token_buffer = []

    def __iter__(self):
        return self

    def __next__(self):
        while len(self.token_buffer) < self.seq_len + 1:
            try:
                sample = next(self.dataset_iter)
                tokens = self.tokenizer.encode(sample["text"])
                self.token_buffer.extend(tokens)
            except StopIteration:
                self.dataset_iter = iter(self.dataset)

        seq_tokens = self.token_buffer[:self.seq_len + 1]
        self.token_buffer = self.token_buffer[self.seq_len + 1:]

        return {
            "input_ids": torch.tensor(seq_tokens[:-1], dtype=torch.long),
            "labels": torch.tensor(seq_tokens[1:], dtype=torch.long),
        }


def make_batched_iter(dataset, batch_size):
    """Yield batched dicts from a streaming dataset. Can be called repeatedly."""
    batch_inputs = []
    batch_labels = []

    for sample in dataset:
        batch_inputs.append(sample["input_ids"])
        batch_labels.append(sample["labels"])

        if len(batch_inputs) == batch_size:
            yield {
                "input_ids": torch.stack(batch_inputs),
                "labels": torch.stack(batch_labels),
            }
            batch_inputs = []
            batch_labels = []


def get_profiling_inputs(tokenizer, n_inputs=N_INPUTS, seq_len=256):
    """Get fresh validation inputs for profiling. Creates a new dataset iterator each time."""
    val_ds = C4StreamingDataset(tokenizer, seq_len=seq_len, split="validation")
    inputs = []
    for i, sample in enumerate(val_ds):
        if i >= n_inputs:
            break
        inputs.append(sample["input_ids"])
    return inputs


# ============================================================================
# Training
# ============================================================================

def train_seed(seed, output_dir, device, num_steps=50000,
               log_interval=100, val_interval=2000,
               checkpoint_interval=999999, skip_existing=True, resume_step=None):

    print(f"\n{'='*80}")
    print(f"[TRAIN] Starting seed {seed}")
    print(f"{'='*80}")

    log_gpu_memory(f"seed-{seed}-start")

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_file = output_dir / f"b1_1b_seed{seed:d}_results.json"
    checkpoint_dir = output_dir / f"b1_1b_seed{seed:d}_ckpts"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if skip_existing and results_file.exists():
        with open(results_file) as f:
            existing = json.load(f)
            if existing.get("completed", False):
                print(f"[TRAIN] Seed {seed} already completed, skipping")
                return existing

    # Model
    model = TransformerARLM(
        vocab_size=50257, seq_len=256, d_model=2048,
        n_layers=24, n_heads=16, d_ff=8192, dropout=0.1,
    ).to(device)

    n_params = model.num_parameters()
    print(f"[MODEL] Parameters: {n_params:,} ({n_params / 1e9:.2f}B)")
    log_gpu_memory(f"seed-{seed}-model-loaded")

    # Optimizer
    BASE_LR = 6e-4
    optimizer = AdamW(model.parameters(), lr=BASE_LR, betas=(0.9, 0.95), weight_decay=0.1)

    def get_lr(step, warmup_steps=2000, total_steps=num_steps):
        if step < warmup_steps:
            return BASE_LR * (step / warmup_steps)
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return BASE_LR * 0.5 * (1 + math.cos(math.pi * progress))

    # Tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Training data
    BATCH_SIZE = 32
    train_ds = C4StreamingDataset(tokenizer, seq_len=256, split="train")
    train_iter = make_batched_iter(train_ds, batch_size=BATCH_SIZE)

    # Validation data
    val_ds = C4StreamingDataset(tokenizer, seq_len=256, split="validation")

    results = {
        "seed": seed,
        "model_params": n_params,
        "architecture": {"n_layers": 24, "d_model": 2048, "n_heads": 16, "d_ff": 8192},
        "profiling_config": {
            "n_inputs": N_INPUTS, "probe_dim": PROBE_DIM,
            "pi_iters": PI_ITERS, "token_pos": TOKEN_POS,
            "method": "per_layer_token_local_jacobian_jvp_vjp",
        },
        "steps_completed": 0,
        "profile_history": [],
        "train_loss_history": [],
        "val_loss_history": [],
        "final_R_ex0": None,
        "hourglass": None,
        "completed": False,
        "total_time_hours": 0.0,
    }

    # Resume
    start_step = 0
    if resume_step is not None:
        ckpt_path = checkpoint_dir / f"b1_1b_seed{seed:d}_step{resume_step:d}.pt"
        if ckpt_path.exists():
            print(f"[TRAIN] Resuming from checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_step = ckpt["step"]
            results = ckpt.get("results", results)

    # Training loop
    train_start = time.time()
    profiling_failures = 0

    for step in range(start_step, num_steps):
        model.train()

        try:
            batch = next(train_iter)
        except StopIteration:
            train_ds.reset()
            train_iter = make_batched_iter(train_ds, batch_size=BATCH_SIZE)
            batch = next(train_iter)

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        with autocast('cuda', dtype=torch.bfloat16):
            logits = model(input_ids)
            loss = F.cross_entropy(logits.view(-1, model.vocab_size), labels.view(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        new_lr = get_lr(step + 1)
        for pg in optimizer.param_groups:
            pg['lr'] = new_lr

        # Log
        if (step + 1) % log_interval == 0:
            print(f"[TRAIN] Step {step+1}/{num_steps}, Loss={loss.item():.4f}, LR={new_lr:.2e}")
            results["train_loss_history"].append({"step": step+1, "loss": loss.item()})
            sys.stdout.flush()

        # Validation loss
        if (step + 1) % val_interval == 0:
            model.eval()
            val_ds.reset()
            val_iter = make_batched_iter(val_ds, batch_size=4)
            val_loss_accum = 0.0
            val_count = 0

            with torch.no_grad():
                for val_batch in itertools.islice(val_iter, 50):
                    vi = val_batch["input_ids"].to(device)
                    vl = val_batch["labels"].to(device)
                    with autocast('cuda', dtype=torch.bfloat16):
                        vlogits = model(vi)
                        vloss = F.cross_entropy(vlogits.view(-1, model.vocab_size), vl.view(-1))
                    val_loss_accum += vloss.item()
                    val_count += 1

            val_avg = val_loss_accum / val_count if val_count > 0 else 0.0
            print(f"[TRAIN] Step {step+1}, Val Loss={val_avg:.4f}")
            results["val_loss_history"].append({"step": step+1, "loss": val_avg})
            sys.stdout.flush()

        # σ₁ Profiling (per-layer token-local Jacobian)
        if (step + 1) % PROFILE_INTERVAL == 0:
            print(f"\n[PROFILE] Profiling at step {step+1}...")
            log_gpu_memory(f"pre-profile-step-{step+1}")

            # Get fresh validation inputs each time
            profile_inputs = get_profiling_inputs(tokenizer, n_inputs=N_INPUTS, seq_len=256)

            if not profile_inputs:
                print("[PROFILE] Failed to get profiling inputs!")
                profiling_failures += 1
                continue

            profile_result = profile_model_sigma1(model, profile_inputs, device)

            # Check if profiling actually worked
            if profile_result.get("profile_failed", False):
                print(f"[PROFILE] Step {step+1}: Profiling FAILED catastrophically")
                profiling_failures += 1
                entry = {
                    "step": step + 1,
                    "R_ex0": None,
                    "hourglass": None,
                    "per_layer_sigma1": [],
                    "profile_failed": True,
                }
            else:
                entry = {
                    "step": step + 1,
                    "R_ex0": profile_result["R_ex0"],
                    "hourglass": profile_result["hourglass"],
                    "per_layer_sigma1": profile_result["per_layer_sigma1"],
                    "failure_rate": profile_result.get("failure_rate", 0),
                }
                results["final_R_ex0"] = profile_result["R_ex0"]
                results["hourglass"] = profile_result["hourglass"]

            if results["val_loss_history"]:
                entry["val_loss"] = results["val_loss_history"][-1]["loss"]

            results["profile_history"].append(entry)

            with open(results_file, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"[PROFILE] Saved to {results_file}")
            log_gpu_memory(f"post-profile-step-{step+1}")
            sys.stdout.flush()

            # Clear CUDA cache after profiling
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # If profiling has failed 3+ times in a row, warn loudly
            if profiling_failures >= 3:
                print(f"[PROFILE] WARNING: {profiling_failures} consecutive profiling failures!")
                print(f"[PROFILE] This seed may have CUDA memory issues.")
                log_gpu_memory("repeated-profile-failure")

        # Checkpoint
        if (step + 1) % checkpoint_interval == 0:
            ckpt_path = checkpoint_dir / f"b1_1b_seed{seed:d}_step{step+1:d}.pt"
            torch.save({
                "step": step + 1, "seed": seed,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "results": results,
            }, ckpt_path)
            print(f"[TRAIN] Checkpoint: {ckpt_path}")
            for old in sorted(checkpoint_dir.glob(f"b1_1b_seed{seed:d}_step*.pt")):
                if old != ckpt_path:
                    old.unlink()
            sys.stdout.flush()

    # Done
    total_hours = (time.time() - train_start) / 3600.0
    results["steps_completed"] = num_steps
    results["total_time_hours"] = total_hours
    results["completed"] = True
    results["profiling_failures"] = profiling_failures

    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n[TRAIN] Seed {seed} complete! {total_hours:.2f}h, R_ex0={results['final_R_ex0']}")
    log_gpu_memory(f"seed-{seed}-end")

    # Explicit cleanup before returning
    del model
    del optimizer
    cleanup_gpu()
    log_gpu_memory(f"seed-{seed}-cleaned")

    return results


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="B1: 1.3B duration seeds with per-layer σ₁ profiling (v3)")
    parser.add_argument("--output-dir", default="/results/b1_1b_duration")
    parser.add_argument("--num-steps", type=int, default=50000)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Specific seeds to run (e.g., --seeds 1042 2042). "
                             "Overrides --seed-base/--num-seeds.")
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--num-seeds", type=int, default=3)
    parser.add_argument("--skip-existing", action="store_true", default=False)
    parser.add_argument("--resume-step", type=int, default=None)

    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Determine which seeds to run
    if args.seeds is not None:
        seeds = args.seeds
    else:
        seeds = [args.seed_base + i * 1000 for i in range(args.num_seeds)]

    print(f"[MAIN] Seeds: {seeds} × {args.num_steps} steps on {device}")
    print(f"[MAIN] Output: {args.output_dir}")
    log_gpu_memory("main-start")

    all_results = []
    for seed_idx, seed in enumerate(seeds):
        print(f"\n[MAIN] === Seed {seed} ({seed_idx+1}/{len(seeds)}) ===")

        # Aggressive cleanup before each seed (except first)
        if seed_idx > 0:
            print(f"[MAIN] Cleaning up GPU before seed {seed}...")
            cleanup_gpu()
            log_gpu_memory(f"pre-seed-{seed}-cleanup")

        try:
            result = train_seed(
                seed=seed, output_dir=output_dir, device=device,
                num_steps=args.num_steps, skip_existing=args.skip_existing,
                resume_step=args.resume_step,
            )
            all_results.append(result)
        except Exception as e:
            print(f"\n[ERROR] Seed {seed} failed: {e}")
            import traceback
            traceback.print_exc()
            log_gpu_memory(f"seed-{seed}-crash")
            # Clean up after crash
            cleanup_gpu()

    # Summary
    print(f"\n{'='*80}")
    print(f"[MAIN] Done! {len(all_results)}/{len(seeds)} seeds completed")
    for r in all_results:
        print(f"  Seed {r['seed']}: R_ex0={r.get('final_R_ex0', 'N/A')}, "
              f"hourglass={r.get('hourglass', 'N/A')}, "
              f"time={r.get('total_time_hours', 0):.2f}h, "
              f"profile_failures={r.get('profiling_failures', 'N/A')}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
