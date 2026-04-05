"""
Hourglass Structure Measurement for Transformer Models
=======================================================
Measures layer-wise information flow using two protocols:
  1. Block hook: L2 norm of each block's output delta (block_out - block_in)
  2. Direct Jacobian: L2 norm of Jacobian of output w.r.t. each layer's input

Computes: ratio, concavity, uscore (Spearman), permutation test p-value.

Requirements:
    pip install torch transformers scipy numpy datasets

Usage:
    python hourglass_measure.py                          # all models, 100 inputs
    python hourglass_measure.py --n_inputs 200           # all models, 200 inputs
    python hourglass_measure.py --models gpt2 gpt2-medium  # specific models
    python hourglass_measure.py --models gpt2 --n_inputs 50 --batch_size 4

On Apple Silicon Mac (M4):
    python hourglass_measure.py --device mps --n_inputs 100 --batch_size 8

Recommended for your setup (M4, 24GB):
    # Start with one model to validate, then scale up
    python hourglass_measure.py --models gpt2 --n_inputs 100 --device mps
    # Full run (all 8 models, ~2-4 hours on MPS depending on Jacobian)
    python hourglass_measure.py --n_inputs 100 --device mps --output full_results.json
    # Go big for statistical power (200+ inputs, overnight run)
    python hourglass_measure.py --n_inputs 200 --device mps --output big_results.json
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM

warnings.filterwarnings("ignore")

# ── Model registry ──────────────────────────────────────────────────────────

MODEL_REGISTRY = {
    "gpt2": {
        "name": "GPT-2 124M",
        "hf_id": "gpt2",
        "type": "causal",
        "layer_attr": "transformer.h",
    },
    "gpt2-medium": {
        "name": "GPT-2 355M",
        "hf_id": "gpt2-medium",
        "type": "causal",
        "layer_attr": "transformer.h",
    },
    "pythia-160m": {
        "name": "Pythia-160M",
        "hf_id": "EleutherAI/pythia-160m",
        "type": "causal",
        "layer_attr": "gpt_neox.layers",
    },
    "pythia-410m": {
        "name": "Pythia-410M",
        "hf_id": "EleutherAI/pythia-410m",
        "type": "causal",
        "layer_attr": "gpt_neox.layers",
    },
    "roberta-base": {
        "name": "RoBERTa-base",
        "hf_id": "roberta-base",
        "type": "encoder",
        "layer_attr": "encoder.layer",
    },
    "electra-base": {
        "name": "ELECTRA-base",
        "hf_id": "google/electra-base-discriminator",
        "type": "encoder",
        "layer_attr": "encoder.layer",
    },
    "vit-base": {
        "name": "ViT-B/16",
        "hf_id": "google/vit-base-patch16-224",
        "type": "vision",
        "layer_attr": "encoder.layer",
    },
    "deit-base": {
        "name": "DeiT-B",
        "hf_id": "facebook/deit-base-distilled-patch16-224",
        "type": "vision",
        "layer_attr": "encoder.layer",
    },
}


# ── Input generation ────────────────────────────────────────────────────────

def get_text_inputs(tokenizer, n_inputs, max_length=128):
    """Generate diverse text inputs from wikitext or synthetic prompts."""
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        texts = [t for t in ds["text"] if len(t.strip()) > 50]
        if len(texts) < n_inputs:
            texts = texts * (n_inputs // len(texts) + 1)
        texts = texts[:n_inputs]
    except Exception:
        # Fallback: synthetic prompts covering varied domains
        base_prompts = [
            "The history of mathematics begins with",
            "In quantum mechanics, the wave function",
            "The stock market experienced significant",
            "Machine learning algorithms can be categorized",
            "The Renaissance period in European history",
            "Climate change affects global ecosystems through",
            "Neural networks are composed of layers",
            "The theory of evolution by natural selection",
            "Modern architecture draws inspiration from",
            "Cryptocurrency markets have shown volatility",
            "The human brain contains approximately",
            "Photosynthesis is the process by which",
            "International trade agreements shape the",
            "The periodic table organizes chemical elements",
            "Artificial intelligence has transformed industries",
            "Democratic governance relies on institutions",
            "The speed of light in vacuum is",
            "Plate tectonics explains the movement of",
            "Programming languages evolved from early",
            "The immune system defends the body against",
        ]
        texts = []
        for i in range(n_inputs):
            texts.append(base_prompts[i % len(base_prompts)])

    encodings = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    return encodings


def get_vision_inputs(n_inputs):
    """Generate random image tensors (224x224x3) for vision models."""
    # Use seeded random for reproducibility but diverse inputs
    rng = np.random.RandomState(42)
    images = []
    for i in range(n_inputs):
        # Mix of patterns: random noise, gradients, patches
        if i % 3 == 0:
            img = rng.randn(3, 224, 224).astype(np.float32)
        elif i % 3 == 1:
            img = np.zeros((3, 224, 224), dtype=np.float32)
            cx, cy = rng.randint(32, 192, 2)
            r = rng.randint(16, 64)
            y, x = np.ogrid[:224, :224]
            mask = (x - cx)**2 + (y - cy)**2 < r**2
            img[:, mask] = rng.randn(3, mask.sum()).astype(np.float32)
        else:
            img = np.linspace(0, 1, 224*224).reshape(1, 224, 224).repeat(3, axis=0).astype(np.float32)
            img += rng.randn(3, 224, 224).astype(np.float32) * 0.1
        images.append(img)
    pixel_values = torch.tensor(np.stack(images))
    return {"pixel_values": pixel_values}


# ── Layer access helpers ────────────────────────────────────────────────────

def get_layers(model, layer_attr):
    """Navigate dot-separated attribute path to get layer list."""
    obj = model
    for attr in layer_attr.split("."):
        obj = getattr(obj, attr)
    return list(obj)


# ── Block hook protocol ─────────────────────────────────────────────────────

def measure_block_hook(model, layers, inputs, device, batch_size=1):
    """
    Measure L2 norm of each block's contribution: ||block_output - block_input||.
    This captures how much each layer changes the representation.
    """
    n_layers = len(layers)
    n_inputs = next(iter(inputs.values())).shape[0]
    all_profiles = []

    model.eval()

    for batch_start in range(0, n_inputs, batch_size):
        batch_end = min(batch_start + batch_size, n_inputs)
        batch = {k: v[batch_start:batch_end].to(device) for k, v in inputs.items()}
        bs = batch_end - batch_start

        # Storage for hook data
        layer_inputs = {}
        layer_outputs = {}

        def make_hook(layer_idx):
            def hook_fn(module, inp, out):
                # inp is tuple, take first element
                x_in = inp[0].detach()
                # out can be tuple (hidden_states, ...) or tensor
                if isinstance(out, tuple):
                    x_out = out[0].detach()
                else:
                    x_out = out.detach()
                layer_inputs[layer_idx] = x_in
                layer_outputs[layer_idx] = x_out
            return hook_fn

        handles = []
        for i, layer in enumerate(layers):
            h = layer.register_forward_hook(make_hook(i))
            handles.append(h)

        with torch.no_grad():
            model(**batch)

        for h in handles:
            h.remove()

        # Compute per-input, per-layer norms
        for b in range(bs):
            profile = []
            for i in range(n_layers):
                x_in = layer_inputs[i][b]   # (seq_len, hidden) or (patches, hidden)
                x_out = layer_outputs[i][b]
                delta = x_out - x_in
                norm = torch.norm(delta).item()
                profile.append(norm)
            all_profiles.append(profile)

    return np.array(all_profiles)  # (n_inputs, n_layers)


# ── Direct Jacobian protocol ────────────────────────────────────────────────

def measure_direct_jacobian(model, layers, inputs, device, batch_size=1):
    """
    Measure sensitivity of final output to perturbations at each layer's input.
    Uses finite-difference approximation of the Jacobian norm.

    For each layer i, perturb its input and measure how much the final output changes.
    This gives ||d(output)/d(layer_i_input)||_F approximated via random projections.
    """
    n_layers = len(layers)
    n_inputs = next(iter(inputs.values())).shape[0]
    all_profiles = []
    eps = 1e-3
    n_projections = 5  # random directions for Jacobian estimation

    model.eval()

    for input_idx in range(n_inputs):
        single_input = {k: v[input_idx:input_idx+1].to(device) for k, v in inputs.items()}
        profile = []

        for layer_idx in range(n_layers):
            sensitivities = []

            for proj in range(n_projections):
                # Get baseline output
                baseline_output = [None]
                perturbed_output = [None]

                def make_baseline_hook(lidx):
                    def hook_fn(module, inp, out):
                        if isinstance(out, tuple):
                            baseline_output[0] = out[0].detach().clone()
                        else:
                            baseline_output[0] = out.detach().clone()
                    return hook_fn

                # Run baseline
                h = layers[-1].register_forward_hook(make_baseline_hook(n_layers - 1))
                with torch.no_grad():
                    model(**single_input)
                h.remove()

                # Now run with perturbation at layer_idx input
                rng = torch.Generator(device=device)
                rng.manual_seed(input_idx * n_projections * n_layers + layer_idx * n_projections + proj)

                perturbation = [None]

                def make_perturb_hook(lidx, seed):
                    def hook_fn(module, inp):
                        x = inp[0]
                        g = torch.Generator(device=x.device)
                        g.manual_seed(seed)
                        noise = torch.randn_like(x, generator=g)
                        noise = noise / (torch.norm(noise) + 1e-10) * eps
                        perturbation[0] = noise
                        return (x + noise,) + inp[1:]
                    return hook_fn

                def make_capture_hook():
                    def hook_fn(module, inp, out):
                        if isinstance(out, tuple):
                            perturbed_output[0] = out[0].detach().clone()
                        else:
                            perturbed_output[0] = out.detach().clone()
                    return hook_fn

                seed = input_idx * n_projections * n_layers + layer_idx * n_projections + proj
                h1 = layers[layer_idx].register_forward_pre_hook(make_perturb_hook(layer_idx, seed))
                h2 = layers[-1].register_forward_hook(make_capture_hook())

                with torch.no_grad():
                    model(**single_input)

                h1.remove()
                h2.remove()

                if baseline_output[0] is not None and perturbed_output[0] is not None:
                    delta_out = torch.norm(perturbed_output[0] - baseline_output[0]).item()
                    sensitivity = delta_out / eps
                    sensitivities.append(sensitivity)

            # Average across random projections
            profile.append(np.mean(sensitivities) if sensitivities else 0.0)

        all_profiles.append(profile)

        if (input_idx + 1) % 10 == 0:
            print(f"    Jacobian: {input_idx + 1}/{n_inputs} inputs done")

    return np.array(all_profiles)  # (n_inputs, n_layers)


# ── Metrics ─────────────────────────────────────────────────────────────────

def compute_metrics(profiles, n_permutations=2000):
    """
    Given (n_inputs, n_layers) array of per-input layer profiles,
    compute hourglass metrics.
    """
    n_inputs, n_layers = profiles.shape
    mean_profile = profiles.mean(axis=0).tolist()

    # Per-input ratio: mean(middle) / mean(edges)
    per_input_ratios = []
    for i in range(n_inputs):
        p = profiles[i]
        edges = (p[0] + p[-1]) / 2
        middle = np.mean(p[1:-1])
        if edges > 0:
            per_input_ratios.append(middle / edges)
    ratio = float(np.mean(per_input_ratios))

    # Concavity: area between linear interpolation and actual profile
    # Per-input, then averaged
    per_input_concavities = []
    for i in range(n_inputs):
        p = profiles[i]
        linear_interp = np.linspace(p[0], p[-1], n_layers)
        concavity = float(np.sum(linear_interp[1:-1] - p[1:-1]))
        per_input_concavities.append(concavity)
    concavity = float(np.mean(per_input_concavities))

    # U-score: Spearman correlation between first-layer and last-layer
    # activation magnitudes across inputs
    first_layer_vals = profiles[:, 0]
    last_layer_vals = profiles[:, -1]
    if np.std(first_layer_vals) > 0 and np.std(last_layer_vals) > 0:
        uscore_rho, uscore_p = stats.spearmanr(first_layer_vals, last_layer_vals)
    else:
        uscore_rho, uscore_p = 0.0, 1.0

    # Permutation test: is the observed ratio significantly < 1?
    # Null hypothesis: layer ordering doesn't matter
    # Permute layer indices for each input independently, recompute ratio
    observed_ratio = ratio
    count_leq = 0
    rng = np.random.RandomState(42)
    for _ in range(n_permutations):
        perm_ratios = []
        for i in range(n_inputs):
            p = profiles[i]
            perm_idx = rng.permutation(n_layers)
            p_perm = p[perm_idx]
            edges = (p_perm[0] + p_perm[-1]) / 2
            middle = np.mean(p_perm[1:-1])
            if edges > 0:
                perm_ratios.append(middle / edges)
        perm_ratio = np.mean(perm_ratios)
        if perm_ratio <= observed_ratio:
            count_leq += 1
    perm_p = count_leq / n_permutations

    is_hourglass = ratio < 1.0 and concavity > 0

    return {
        "mean_profile": mean_profile,
        "per_input_profiles": profiles.tolist(),
        "ratio": ratio,
        "uscore_rho": float(uscore_rho),
        "uscore_p": float(uscore_p),
        "concavity": concavity,
        "perm_p": perm_p,
        "is_hourglass": is_hourglass,
        "n_inputs": n_inputs,
    }


# ── Main measurement loop ──────────────────────────────────────────────────

def measure_model(model_key, n_inputs, batch_size, device):
    """Run both protocols on a single model."""
    info = MODEL_REGISTRY[model_key]
    print(f"\n{'='*60}")
    print(f"Model: {info['name']} ({info['hf_id']})")
    print(f"{'='*60}")

    # Load model
    t0 = time.time()
    if info["type"] == "causal":
        model = AutoModelForCausalLM.from_pretrained(info["hf_id"])
    else:
        model = AutoModel.from_pretrained(info["hf_id"])
    model = model.to(device).eval()
    print(f"  Loaded in {time.time()-t0:.1f}s")

    layers = get_layers(model, info["layer_attr"])
    n_layers = len(layers)
    print(f"  Layers: {n_layers}")

    # Generate inputs
    if info["type"] == "vision":
        inputs = get_vision_inputs(n_inputs)
    else:
        tokenizer = AutoTokenizer.from_pretrained(info["hf_id"])
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        inputs = get_text_inputs(tokenizer, n_inputs)
        # Remove token_type_ids if present (GPT2 doesn't use them)
        if "token_type_ids" in inputs:
            del inputs["token_type_ids"]

    # Protocol 1: Block hook
    print(f"\n  Running block hook protocol ({n_inputs} inputs)...")
    t0 = time.time()
    block_profiles = measure_block_hook(model, layers, inputs, device, batch_size)
    block_time = time.time() - t0
    print(f"  Block hook done in {block_time:.1f}s")

    block_metrics = compute_metrics(block_profiles)
    print(f"  Block ratio={block_metrics['ratio']:.4f}  concavity={block_metrics['concavity']:.2f}  "
          f"perm_p={block_metrics['perm_p']:.4f}  hourglass={block_metrics['is_hourglass']}")

    # Protocol 2: Direct Jacobian
    print(f"\n  Running direct Jacobian protocol ({n_inputs} inputs)...")
    t0 = time.time()
    jacobian_profiles = measure_direct_jacobian(model, layers, inputs, device, batch_size)
    jacobian_time = time.time() - t0
    print(f"  Jacobian done in {jacobian_time:.1f}s")

    jacobian_metrics = compute_metrics(jacobian_profiles)
    print(f"  Jacobian ratio={jacobian_metrics['ratio']:.4f}  concavity={jacobian_metrics['concavity']:.2f}  "
          f"perm_p={jacobian_metrics['perm_p']:.4f}  hourglass={jacobian_metrics['is_hourglass']}")

    # Cleanup
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": info["name"],
        "hf_id": info["hf_id"],
        "n_layers": n_layers,
        "block_hook": block_metrics,
        "direct_jacobian": jacobian_metrics,
        "protocol_comparison": {
            "ratio_block": block_metrics["ratio"],
            "ratio_direct": jacobian_metrics["ratio"],
            "ratio_difference": block_metrics["ratio"] - jacobian_metrics["ratio"],
            "both_hourglass": block_metrics["is_hourglass"] and jacobian_metrics["is_hourglass"],
            "block_hourglass": block_metrics["is_hourglass"],
            "direct_hourglass": jacobian_metrics["is_hourglass"],
        },
        "timing": {
            "block_hook_seconds": block_time,
            "jacobian_seconds": jacobian_time,
        },
    }


def print_summary(results):
    """Print a formatted summary table."""
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}\n")

    print(f"{'Model':<20} {'N_in':>5} {'Blk Ratio':>10} {'Dir Ratio':>10} "
          f"{'Blk perm_p':>11} {'Dir perm_p':>11} {'HG?':>5}")
    print("-" * 80)
    for r in results:
        bh = r["block_hook"]
        dj = r["direct_jacobian"]
        pc = r["protocol_comparison"]
        hg = "YES" if pc["both_hourglass"] else "no"
        print(f"{r['model']:<20} {bh['n_inputs']:>5} {bh['ratio']:>10.4f} {dj['ratio']:>10.4f} "
              f"{bh['perm_p']:>11.4f} {dj['perm_p']:>11.4f} {hg:>5}")

    print(f"\n{'Model':<20} {'Blk Concav':>11} {'Dir Concav':>11} "
          f"{'Blk u_rho':>10} {'Blk u_p':>10} {'Dir u_rho':>10} {'Dir u_p':>10}")
    print("-" * 85)
    for r in results:
        bh = r["block_hook"]
        dj = r["direct_jacobian"]
        print(f"{r['model']:<20} {bh['concavity']:>11.2f} {dj['concavity']:>11.2f} "
              f"{bh['uscore_rho']:>10.4f} {bh['uscore_p']:>10.4f} "
              f"{dj['uscore_rho']:>10.4f} {dj['uscore_p']:>10.4f}")


# ── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Measure hourglass structure in transformers")
    parser.add_argument("--models", nargs="+", default=list(MODEL_REGISTRY.keys()),
                        choices=list(MODEL_REGISTRY.keys()),
                        help="Which models to measure")
    parser.add_argument("--n_inputs", type=int, default=100,
                        help="Number of inputs per model (default: 100)")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for block hook (default: 4)")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: cpu, cuda, mps, or auto")
    parser.add_argument("--output", type=str, default="hourglass_results.json",
                        help="Output JSON file path")
    parser.add_argument("--n_permutations", type=int, default=2000,
                        help="Number of permutations for significance test")
    args = parser.parse_args()

    # Device selection
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    print(f"Device: {device}")
    print(f"Models: {args.models}")
    print(f"Inputs per model: {args.n_inputs}")

    results = []
    for model_key in args.models:
        try:
            result = measure_model(model_key, args.n_inputs, args.batch_size, device)
            results.append(result)
        except Exception as e:
            print(f"\n  ERROR on {model_key}: {e}")
            import traceback
            traceback.print_exc()

    # Save results
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")

    # Print summary
    print_summary(results)


if __name__ == "__main__":
    main()
