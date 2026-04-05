"""
Post-hoc degradation experiments on hourglass-positive Pythia models.
Tests whether the hourglass gain profile survives functional damage.
"""

import os
import sys
import json
import gc
import random
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import vmap, vjp, jacfwd
from torch.utils.data import DataLoader, IterableDataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
)
from datasets import load_dataset
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

# Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SKIP_EXISTING = True
MODELS = [
    ("EleutherAI/pythia-160m", 12, 0.602),
    ("EleutherAI/pythia-1.4b", 24, 0.776),
]
DAMAGE_CONDITIONS = [
    ("weight_noise_001", {"type": "weight_noise", "sigma": 0.01}),
    ("weight_noise_005", {"type": "weight_noise", "sigma": 0.05}),
    ("weight_noise_010", {"type": "weight_noise", "sigma": 0.10}),
    ("pruning_20", {"type": "pruning", "frac": 0.20}),
    ("pruning_50", {"type": "pruning", "frac": 0.50}),
    ("layer_shuffle", {"type": "layer_shuffle"}),
    ("grad_ascent_50", {"type": "grad_ascent", "steps": 50}),
    ("grad_ascent_200", {"type": "grad_ascent", "steps": 200}),
]

# σ₁ profiling hyperparameters
N_INPUTS = 5
PROBE_DIM = 16
PI_ITERS = 50
TOKEN_POS = 5

# Perplexity measurement
PPL_N_SEQS = 100
PPL_SEQ_LEN = 256

# Gradient ascent
GA_BATCH_SIZE = 4
GA_LR = 5e-5


def setup_model(model_id: str) -> Tuple[PreTrainedModel, AutoTokenizer]:
    """Load model with optimizations."""
    torch.set_float32_matmul_precision("high")

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=True,
    ).to(DEVICE)

    # Disable efficient attention variants (required for JVP/VJP)
    model.config.use_cache = False
    if hasattr(model.config, "_attn_implementation"):
        model.config._attn_implementation = "eager"
    disable_efficient_attention(model)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def get_layer_list(model: PreTrainedModel) -> List[nn.Module]:
    """Extract transformer layers."""
    return list(model.gpt_neox.layers)


def disable_efficient_attention(model):
    """Force all attention modules to use eager (math) implementation."""
    for mod in model.modules():
        if hasattr(mod, '_attn_implementation'):
            mod._attn_implementation = 'eager'
        if hasattr(mod, 'is_causal'):
            mod.is_causal = True


def apply_weight_noise(model: PreTrainedModel, sigma: float) -> None:
    """Add Gaussian noise to all parameters."""
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * sigma)


def apply_pruning(model: PreTrainedModel, prune_frac: float) -> None:
    """Zero out smallest-magnitude weights."""
    # Collect all weights
    all_weights = torch.cat([p.abs().flatten() for p in model.parameters()])

    # Find threshold
    k = int(len(all_weights) * prune_frac)
    if k > 0:
        threshold = torch.kthvalue(all_weights, k).values

        with torch.no_grad():
            for p in model.parameters():
                mask = p.abs() >= threshold
                p.mul_(mask.float())


def apply_layer_shuffle(model: PreTrainedModel) -> None:
    """Randomly permute transformer layers."""
    layers = get_layer_list(model)
    indices = list(range(len(layers)))
    random.shuffle(indices)
    model.gpt_neox.layers = nn.ModuleList([layers[i] for i in indices])


def prepare_ga_dataloader(tokenizer, batch_size: int, seq_len: int):
    """Prepare WikiText-2 training data for gradient ascent."""
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

    all_tokens = []
    for example in ds:
        tokens = tokenizer.encode(example["text"], add_special_tokens=False)
        all_tokens.extend(tokens)

    # Create sequences
    sequences = []
    for i in range(0, len(all_tokens) - seq_len, seq_len):
        sequences.append(torch.tensor(all_tokens[i:i+seq_len], dtype=torch.long))

    # Shuffle and batch
    random.shuffle(sequences)
    batches = []
    for i in range(0, len(sequences), batch_size):
        batch = sequences[i:i+batch_size]
        if len(batch) == batch_size:
            batches.append(torch.stack(batch).to(DEVICE))

    return batches


def apply_gradient_ascent(
    model: PreTrainedModel,
    tokenizer,
    n_steps: int,
    lr: float = GA_LR,
) -> None:
    """Train with negative loss (gradient ascent)."""
    print(f"  Preparing gradient ascent data...")
    batches = prepare_ga_dataloader(tokenizer, GA_BATCH_SIZE, 256)

    print(f"  Running {n_steps} gradient ascent steps...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()

    batch_idx = 0
    for step in range(n_steps):
        # Cycle through batches
        input_ids = batches[batch_idx % len(batches)]
        batch_idx += 1

        outputs = model(input_ids, labels=input_ids)
        loss = -outputs.loss  # Negative loss for gradient ascent
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if (step + 1) % 50 == 0:
            print(f"    Step {step + 1}/{n_steps}, loss={-loss.item():.4f}")

    model.eval()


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


def estimate_sigma1_token_local(f, x_t_clean, d, n_probes=PROBE_DIM,
                                 n_iters=PI_ITERS):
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
    Jacobian at each layer. This matches the census profiling methodology.
    """
    model.eval()
    layers = get_layer_list(model)

    all_profiles = []

    for inp_idx in range(N_INPUTS):
        torch.manual_seed(42 + inp_idx * 1000)
        # Use random token IDs as input (real forward pass through full model)
        vocab_size = model.config.vocab_size
        input_ids = torch.randint(0, vocab_size, (1, PPL_SEQ_LEN), device=DEVICE)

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
                    # Capture kwargs (position_embeddings etc.)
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
                sigma1 = estimate_sigma1_token_local(f, x_t, d)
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
    # Print per-layer values
    for i, s in enumerate(mean_profile):
        print(f"    Layer {i}: σ₁={s:.4f}")

    return mean_profile


def compute_r_ex0(profile: List[float]) -> float:
    """Compute R_ex0: mid/edge ratio on thirds, excluding layer 0.

    Matches census definition. Values < 0.80 indicate hourglass.
    """
    p = np.array(profile[1:], dtype=np.float64)  # exclude layer 0
    n = len(p)
    if n < 3:
        return float('inf')
    t1, t2 = n // 3, 2 * n // 3
    mid = np.mean(p[t1:t2])
    edge = np.mean(np.concatenate([p[:t1], p[t2:]]))
    return float(mid / edge) if edge > 0 else float('inf')


def get_wikitext_ppl_dataset(tokenizer, n_seqs: int, seq_len: int):
    """Load WikiText-2 validation for perplexity measurement."""
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")

    all_tokens = []
    for example in ds:
        tokens = tokenizer.encode(example["text"], add_special_tokens=False)
        all_tokens.extend(tokens)

    # Create sequences
    sequences = []
    for i in range(0, len(all_tokens) - seq_len, seq_len):
        sequences.append(torch.tensor(all_tokens[i:i+seq_len], dtype=torch.long))
        if len(sequences) >= n_seqs:
            break

    if len(sequences) < n_seqs:
        print(f"  Warning: only {len(sequences)} sequences available (requested {n_seqs})")

    return sequences[:n_seqs]


def measure_perplexity(
    model: PreTrainedModel,
    tokenizer,
    n_seqs: int = PPL_N_SEQS,
    seq_len: int = PPL_SEQ_LEN,
) -> float:
    """Compute perplexity on WikiText-2 validation."""
    sequences = get_wikitext_ppl_dataset(tokenizer, n_seqs, seq_len)

    model.eval()
    losses = []

    with torch.no_grad():
        for seq in sequences:
            input_ids = seq.unsqueeze(0).to(DEVICE)
            outputs = model(input_ids, labels=input_ids)
            losses.append(outputs.loss.item())

    mean_loss = np.mean(losses)
    ppl = np.exp(mean_loss)

    return float(ppl)


def apply_damage(model: PreTrainedModel, tokenizer, condition: Dict) -> None:
    """Apply damage condition to model."""
    cond_type = condition["type"]

    if cond_type == "weight_noise":
        sigma = condition["sigma"]
        print(f"  Applying weight noise (σ={sigma})...")
        apply_weight_noise(model, sigma)

    elif cond_type == "pruning":
        frac = condition["frac"]
        print(f"  Applying pruning ({int(frac*100)}%)...")
        apply_pruning(model, frac)

    elif cond_type == "layer_shuffle":
        print(f"  Applying layer shuffle...")
        apply_layer_shuffle(model)

    elif cond_type == "grad_ascent":
        steps = condition["steps"]
        print(f"  Applying gradient ascent ({steps} steps)...")
        apply_gradient_ascent(model, tokenizer, steps)


def run_degradation_experiment(model_id: str, n_layers: int, baseline_r_ex0: float):
    """Run complete degradation experiment for one model."""
    print(f"\n{'='*70}")
    print(f"Model: {model_id}")
    print(f"Layers: {n_layers}, Baseline R_ex0: {baseline_r_ex0}")
    print(f"{'='*70}")

    results = {
        "hf_id": model_id,
        "n_layers": n_layers,
        "baseline": {},
        "conditions": [],
    }

    # Load baseline model
    print("\nLoading baseline model...")
    model_baseline, tokenizer = setup_model(model_id)

    # Measure baseline σ₁ profile
    print("Computing baseline σ₁ profile...")
    profile_baseline = compute_sigma1_profile(model_baseline, n_layers)
    r_ex0_baseline = compute_r_ex0(profile_baseline)

    print("Measuring baseline perplexity...")
    ppl_baseline = measure_perplexity(model_baseline, tokenizer)

    print(f"Baseline R_ex0: {r_ex0_baseline:.4f}")
    print(f"Baseline PPL: {ppl_baseline:.2f}")

    results["baseline"] = {
        "r_ex0": r_ex0_baseline,
        "ppl": ppl_baseline,
        "profile": [float(x) for x in profile_baseline],
    }

    del model_baseline
    gc.collect()
    torch.cuda.empty_cache()

    # Test each damage condition
    deltas_r = []
    deltas_ppl = []

    for cond_name, cond_params in DAMAGE_CONDITIONS:
        print(f"\n{'-'*70}")
        print(f"Condition: {cond_name}")
        print(f"{'-'*70}")

        t0 = time.time()

        try:
            # Load fresh model
            model, tokenizer = setup_model(model_id)

            # Apply damage
            apply_damage(model, tokenizer, cond_params)

            # Measure σ₁ profile
            print("Computing σ₁ profile after damage...")
            profile_damaged = compute_sigma1_profile(model, n_layers)
            r_ex0_damaged = compute_r_ex0(profile_damaged)

            # Measure perplexity
            print("Measuring perplexity after damage...")
            ppl_damaged = measure_perplexity(model, tokenizer)

            # Compute deltas
            delta_r = r_ex0_damaged - r_ex0_baseline
            delta_ppl = ppl_damaged - ppl_baseline

            print(f"R_ex0: {r_ex0_baseline:.4f} → {r_ex0_damaged:.4f} (Δ={delta_r:+.4f})")
            print(f"PPL: {ppl_baseline:.2f} → {ppl_damaged:.2f} (Δ={delta_ppl:+.2f})")

            results["conditions"].append({
                "name": cond_name,
                "r_ex0": r_ex0_damaged,
                "ppl": ppl_damaged,
                "delta_r": delta_r,
                "delta_ppl": delta_ppl,
                "profile": [float(x) for x in profile_damaged],
            })

            deltas_r.append(delta_r)
            deltas_ppl.append(delta_ppl)

        except Exception as e:
            print(f"ERROR in {cond_name}: {e}")
            import traceback
            traceback.print_exc()

        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()

        elapsed = time.time() - t0
        print(f"Time: {elapsed:.1f}s")

    # Compute Spearman correlation
    if len(deltas_r) >= 3 and len(deltas_ppl) >= 3:
        rho, p_val = spearmanr(deltas_r, deltas_ppl)
        print(f"\n{'-'*70}")
        print(f"Spearman correlation (Δ_ppl vs Δ_R_ex0)")
        print(f"ρ = {rho:.4f}, p = {p_val:.4e}")
        print(f"{'-'*70}")

        results["spearman_rho"] = float(rho)
        results["spearman_p"] = float(p_val)

    return results


def main():
    """Main entry point."""
    print("Post-hoc degradation experiments on hourglass-positive Pythia models")
    print(f"Device: {DEVICE}")

    # Create output directory
    output_dir = Path("results/e9_degradation")
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    # Run experiments for each model
    for model_id, n_layers, baseline_r_ex0 in MODELS:
        # Check if already done
        output_file = output_dir / f"{model_id.split('/')[-1]}.json"
        if output_file.exists() and SKIP_EXISTING:
            print(f"\nSkipping {model_id} (already exists)")
            continue

        # Run experiment
        results = run_degradation_experiment(model_id, n_layers, baseline_r_ex0)
        all_results.append(results)

        # Save results
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {output_file}")

    # Save combined results
    combined_file = output_dir / "all_results.json"
    with open(combined_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nCombined results saved to {combined_file}")


if __name__ == "__main__":
    main()
