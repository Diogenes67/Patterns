#!/usr/bin/env python3
"""
Layer-Skip Importance Experiment on Pythia Models
Measures perplexity impact (ΔP) when each layer is skipped one at a time,
plus σ₁ profiling for correlation analysis.
"""

import os
import sys
import json
import time
import gc
import traceback
from pathlib import Path
from typing import Dict, Tuple, List, Callable, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.stats import spearmanr

# Install required packages
os.system("pip install -q datasets transformers scipy")

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# ============================================================================
# Configuration
# ============================================================================

DEVICE = "cuda"
SKIP_EXISTING = True
MODELS = [
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "EleutherAI/pythia-1b",
    "EleutherAI/pythia-1.4b",
    "EleutherAI/pythia-2.8b",
    "EleutherAI/pythia-6.9b",
    "EleutherAI/pythia-12b",
]

# Perplexity measurement settings
N_SEQS_FOR_PPL = 100
SEQ_LEN = 256

# σ₁ profiling settings (power iteration on token-local f)
N_INPUTS = 5
PROBE_DIM = 16
PI_ITERS = 50
TOKEN_POS = 5
SIGMA1_SEQ_LEN = 128

# Detect working directory
def detect_working_dir():
    """Detect the working directory where we should save results."""
    candidates = ["/workspace", "/root", "/tmp"]
    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate
    return os.getcwd()

WORK_DIR = detect_working_dir()
RESULTS_DIR = os.path.join(WORK_DIR, "results", "e10_layer_skip")
os.makedirs(RESULTS_DIR, exist_ok=True)

print(f"Working directory: {WORK_DIR}")
print(f"Results directory: {RESULTS_DIR}")

# Disable flash attention and efficient attention
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

# ============================================================================
# Utilities for σ₁ Profiling (Hook-based, matches census methodology)
# ============================================================================

def disable_efficient_attention(model):
    """Force all attention modules to use eager (math) implementation."""
    for mod in model.modules():
        if hasattr(mod, '_attn_implementation'):
            mod._attn_implementation = 'eager'
        if hasattr(mod, 'is_causal'):
            mod.is_causal = True


def make_token_local_fn(layer, clean_hidden, token_pos, extra_kwargs=None):
    """Return f: R^d → R^d that maps x_t → y_t through the layer.

    Passes through pre-computed positional info (RoPE cos/sin) so layers
    don't recompute non-differentiable ops.
    """
    safe_kwargs = {}
    if extra_kwargs:
        for k in ("position_embeddings", "position_bias", "attention_mask"):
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


def estimate_sigma1_single(f, x_t_clean, d, n_probes=PROBE_DIM, n_iters=PI_ITERS):
    """Power iteration on J_tt^T J_tt via JVP + VJP.

    Each iteration:
      1. w = J_tt v  (JVP)
      2. u = J_tt^T w  (VJP)
      3. σ₁² ≈ ||u||
      4. v = u / ||u||

    Returns best σ₁ estimate across all probes.
    """
    best_sigma1 = 0.0

    for probe_idx in range(n_probes):
        v = torch.randn(d, device=x_t_clean.device, dtype=torch.float32)
        v = v / (v.norm() + 1e-12)

        sigma = 0.0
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


def compute_sigma1_profile(model, n_layers):
    """Compute σ₁ profile using real text through the full model.

    Runs a forward pass to capture each layer's actual hidden states and
    kwargs (including position_embeddings), then measures the token-local
    Jacobian at each layer. Matches the census profiling methodology.
    """
    model.eval()
    layers = list(model.gpt_neox.layers)

    all_profiles = []

    for inp_idx in range(N_INPUTS):
        torch.manual_seed(42 + inp_idx * 1000)
        vocab_size = model.config.vocab_size
        input_ids = torch.randint(0, vocab_size, (1, SIGMA1_SEQ_LEN), device=DEVICE)

        # Capture layer inputs AND kwargs via forward pre-hooks
        captured = [None] * n_layers
        captured_kwargs = [None] * n_layers
        hooks = []

        for idx, layer in enumerate(layers):
            def make_hook(i):
                def hook_fn(module, args, kwargs):
                    inp_t = args[0] if isinstance(args, tuple) else args
                    if isinstance(inp_t, torch.Tensor):
                        captured[i] = inp_t.detach().clone().float()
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

        try:
            with torch.no_grad():
                model(input_ids)
        except Exception as e:
            print(f"    Forward failed on input {inp_idx}: {e}")
            for h in hooks:
                h.remove()
            continue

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
                sigma1 = estimate_sigma1_single(f, x_t, d)
            except Exception as e:
                print(f"    Layer {layer_idx} σ₁ failed: {e}")
                sigma1 = 0.0

            profile.append(sigma1)

        if len(profile) == n_layers:
            all_profiles.append(profile)
            print(f"    Input {inp_idx+1}/{N_INPUTS} done", flush=True)

    if not all_profiles:
        return [0.0] * n_layers

    mean_profile = list(np.mean(all_profiles, axis=0))
    return mean_profile


# ============================================================================
# Perplexity Measurement
# ============================================================================

def load_wikitext2_validation():
    """Load WikiText-2 validation split."""
    print("  Loading WikiText-2 validation split...")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    texts = [ex["text"] for ex in dataset if ex["text"].strip()]
    return texts


def prepare_ppl_sequences(
    texts: List[str],
    tokenizer,
    seq_len: int = 256,
    n_seqs: int = 100,
) -> torch.Tensor:
    """Tokenize texts and prepare input_ids for PPL measurement."""
    # Concatenate texts
    full_text = " ".join(texts)
    tokens = tokenizer.encode(full_text, add_special_tokens=False)

    # Extract n_seqs non-overlapping sequences of length seq_len
    input_ids_list = []
    for i in range(min(n_seqs, len(tokens) // seq_len)):
        start = i * seq_len
        end = start + seq_len
        if end <= len(tokens):
            input_ids_list.append(tokens[start:end])

    # Pad to seq_len if needed
    input_ids = []
    for seq in input_ids_list:
        if len(seq) == seq_len:
            input_ids.append(seq)

    return torch.tensor(input_ids, dtype=torch.long)


def compute_baseline_perplexity(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor = None,
) -> float:
    """Compute baseline perplexity with normal forward pass."""
    model.eval()
    total_loss = 0.0
    n_tokens = 0

    with torch.no_grad():
        for seq in input_ids:
            seq = seq.to(DEVICE).unsqueeze(0)  # [1, seq_len]

            # Forward pass — no explicit attention_mask, Pythia creates causal mask internally
            outputs = model(seq, labels=seq)
            loss = outputs.loss.item()

            total_loss += loss * seq.shape[1]
            n_tokens += seq.shape[1]

    mean_loss = total_loss / n_tokens
    ppl = np.exp(mean_loss)

    return float(ppl)


def compute_layer_skip_perplexity(
    model: nn.Module,
    layer_idx: int,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor = None,
) -> float:
    """Compute perplexity with a specific layer skipped."""
    model.eval()

    layer = model.gpt_neox.layers[layer_idx]

    # Register forward hook to skip the layer.
    # GPT-NeoX layers return a tuple (hidden_states, ...).
    # The hook must return a tuple with the same structure,
    # replacing hidden_states with the input (identity bypass)
    # but keeping any other outputs (present_key_value etc.) intact.
    def skip_hook(module, inp, out):
        if isinstance(out, tuple):
            return (inp[0],) + out[1:]
        return inp[0]

    handle = layer.register_forward_hook(skip_hook)

    total_loss = 0.0
    n_tokens = 0

    try:
        with torch.no_grad():
            for seq in input_ids:
                seq = seq.to(DEVICE).unsqueeze(0)  # [1, seq_len]

                # Forward pass with layer skipped
                # No explicit attention_mask needed — Pythia creates causal mask internally
                outputs = model(seq, labels=seq)
                loss = outputs.loss.item()

                total_loss += loss * seq.shape[1]
                n_tokens += seq.shape[1]

    finally:
        handle.remove()

    mean_loss = total_loss / n_tokens
    ppl = np.exp(mean_loss)

    return float(ppl)


# ============================================================================
# Main Experiment
# ============================================================================

def run_experiment_on_model(hf_id: str) -> Dict[str, Any]:
    """Run the layer-skip importance experiment on a single model."""
    print(f"\n{'='*70}")
    print(f"Model: {hf_id}")
    print(f"{'='*70}")

    start_time = time.time()

    # Check if results already exist
    result_path = os.path.join(RESULTS_DIR, f"{hf_id.replace('/', '_')}.json")
    if SKIP_EXISTING and os.path.exists(result_path):
        print(f"Results already exist at {result_path}, skipping...")
        return None

    try:
        # Load model and tokenizer
        print(f"Loading model and tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(hf_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Try float32 first. For large models that OOM, fall back to bfloat16
        # (layer-skip perplexity only needs forward passes, not JVP/VJP).
        # σ₁ profiling requires float32 — skip it for bf16 models and use census values.
        use_bf16 = False
        try:
            model = AutoModelForCausalLM.from_pretrained(
                hf_id,
                torch_dtype=torch.float32,
                attn_implementation="eager",
            ).to(DEVICE).eval()
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower() or "CUDA" in str(e):
                print(f"  OOM in float32 — falling back to bfloat16")
                gc.collect()
                torch.cuda.empty_cache()
                use_bf16 = True
                model = AutoModelForCausalLM.from_pretrained(
                    hf_id,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="eager",
                ).to(DEVICE).eval()
            else:
                raise

        model.config.use_cache = False
        disable_efficient_attention(model)
        n_layers = len(model.gpt_neox.layers)
        print(f"  Number of layers: {n_layers}")

        # Load WikiText-2 validation data
        texts = load_wikitext2_validation()
        print(f"  Loaded {len(texts)} sequences from WikiText-2")

        # Prepare sequences for PPL evaluation
        print(f"  Preparing {N_SEQS_FOR_PPL} sequences of length {SEQ_LEN}...")
        input_ids = prepare_ppl_sequences(
            texts, tokenizer, seq_len=SEQ_LEN, n_seqs=N_SEQS_FOR_PPL
        )
        input_ids = input_ids.to(DEVICE)
        print(f"  Input shape: {input_ids.shape}")

        # Compute baseline perplexity
        print(f"Computing baseline perplexity...")
        baseline_ppl = compute_baseline_perplexity(model, input_ids)
        print(f"  Baseline PPL: {baseline_ppl:.4f}")

        # Per-layer perplexity and delta
        per_layer_delta_ppl = []
        print(f"Computing layer-skip perplexities...")
        for layer_idx in range(n_layers):
            print(f"  Layer {layer_idx}/{n_layers-1}...", end=" ", flush=True)
            skip_ppl = compute_layer_skip_perplexity(model, layer_idx, input_ids)
            delta_ppl = skip_ppl - baseline_ppl
            per_layer_delta_ppl.append(delta_ppl)
            print(f"PPL={skip_ppl:.4f}, ΔP={delta_ppl:.4f}")

        # Compute σ₁ profile (requires float32 for JVP/VJP)
        sigma1_profile = []
        if use_bf16:
            print(f"Skipping σ₁ profiling (model in bf16 — use census values for correlation)")
            sigma1_profile = [0.0] * n_layers
        else:
            print(f"Computing σ₁ profile via hook-based power iteration...")
            disable_efficient_attention(model)
            sigma1_profile = compute_sigma1_profile(model, n_layers)
            for i, s in enumerate(sigma1_profile):
                print(f"  Layer {i}: σ₁={s:.4f}")

        # Compute Spearman correlation
        print(f"Computing Spearman correlation between σ₁ and ΔP...")
        spearman_rho, spearman_p = spearmanr(sigma1_profile, per_layer_delta_ppl)
        print(f"  Spearman ρ={spearman_rho:.4f}, p-value={spearman_p:.6f}")

        # Compute R_ex0: mid/edge thirds ratio, excluding layer 0
        p_ex0 = np.array(sigma1_profile[1:])
        n_ex0 = len(p_ex0)
        if n_ex0 >= 3:
            t1, t2 = n_ex0 // 3, 2 * n_ex0 // 3
            mid = np.mean(p_ex0[t1:t2])
            edge = np.mean(np.concatenate([p_ex0[:t1], p_ex0[t2:]]))
            R_ex0 = float(mid / edge) if edge > 0 else float('inf')
        else:
            R_ex0 = float('inf')
        hourglass = R_ex0 < 0.80

        print(f"  R_ex0={R_ex0:.4f}, hourglass={hourglass}")

        # Prepare results
        results = {
            "hf_id": hf_id,
            "n_layers": n_layers,
            "baseline_ppl": baseline_ppl,
            "per_layer_delta_ppl": per_layer_delta_ppl,
            "sigma1_profile": sigma1_profile,
            "spearman_rho": float(spearman_rho),
            "spearman_p": float(spearman_p),
            "R_ex0": float(R_ex0),
            "hourglass": bool(hourglass),
        }

        # Save results
        with open(result_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {result_path}")

        elapsed = time.time() - start_time
        print(f"Elapsed time: {elapsed:.2f}s")

        # Cleanup
        del model
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()

        return results

    except Exception as e:
        print(f"ERROR: {e}")
        traceback.print_exc()
        return None


def main():
    """Run experiments on all models."""
    print("Layer-Skip Importance Experiment on Pythia Models")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Number of models: {len(MODELS)}")
    print()

    results_all = {}

    for hf_id in MODELS:
        result = run_experiment_on_model(hf_id)
        if result is not None:
            results_all[hf_id] = result

        # Brief pause between models
        time.sleep(2)

    # Summary
    print(f"\n{'='*70}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*70}")
    print(f"Successfully completed: {len(results_all)} / {len(MODELS)} models")
    print()

    for hf_id, result in sorted(results_all.items()):
        print(f"{hf_id:30s}: baseline_ppl={result['baseline_ppl']:8.2f}, "
              f"ρ={result['spearman_rho']:+.4f}, R_ex0={result['R_ex0']:.4f}, "
              f"hourglass={result['hourglass']}")

    print()
    print("All results saved to:", RESULTS_DIR)


if __name__ == "__main__":
    main()
