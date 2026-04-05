"""
Cross-Token Jacobian Decomposition Experiment
=============================================

Decomposes the full-sequence Jacobian at each layer into:
1. Within-token (diagonal) components: J_tt (self-influence)
2. Cross-token (off-diagonal) components: J_st (cross-influence)

Measures σ₁ of each to determine whether the hourglass is a within-token phenomenon.

Models tested:
- pythia-160m (12L, HG+): R_ex0=0.602
- pythia-1.4b (24L, HG+): R_ex0=0.776
- pythia-410m (24L, HG-): R_ex0=0.857
- gpt2 (12L, HG-): R_ex0=1.082
"""

import os
import sys
import json
import time
import gc
import warnings
from pathlib import Path
from typing import Tuple, Optional, Dict, List, Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse.linalg import eigsh

# Suppress warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

print("Importing transformers...", flush=True)
from transformers import AutoModelForCausalLM, AutoTokenizer

# =============================================================================
# CONFIGURATION
# =============================================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SKIP_EXISTING = True
SEED = 42

# Experiment settings
N_INPUTS = 5
SEQ_LEN = 128
TOKEN_POS = 5  # Target token for cross-token analysis
K_CROSS = 8    # Number of source tokens to sample for cross-token
PROBE_DIM = 16
PI_ITERS = 30  # Power iteration iterations

# Models to analyze
MODELS = [
    ("EleutherAI/pythia-160m", 12, "pythia", 0.602),   # HG+
    ("EleutherAI/pythia-1.4b", 24, "pythia", 0.776),   # HG+
    ("EleutherAI/pythia-410m", 24, "pythia", 0.857),   # HG-
    ("gpt2", 12, "gpt2", 1.082),                         # HG-
]

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def set_seed(seed: int):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

def get_working_directory() -> Path:
    """Detect working directory and create results folder."""
    # Try to find the mount point
    possible_dirs = [
        Path("/sessions/kind-laughing-newton/mnt/PCI"),
        Path.cwd(),
    ]

    for d in possible_dirs:
        if d.exists():
            return d

    return Path.cwd()

def setup_results_dir() -> Path:
    """Create results directory."""
    work_dir = get_working_directory()
    results_dir = work_dir / "results" / "e5_cross_token"
    results_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results directory: {results_dir}")
    return results_dir

def disable_efficient_attention(model):
    """Disable flash/efficient SDP attention."""
    if hasattr(model, "config"):
        model.config.attn_implementation = "eager"
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)

# =============================================================================
# JACOBIAN ANALYSIS FUNCTIONS
# =============================================================================

def make_token_local_fn(layer, clean_hidden: torch.Tensor, token_pos: int, extra_kwargs: Optional[Dict] = None):
    """
    Create a function that perturbs token_pos's hidden state and reads its output.

    f: R^d → R^d
    f(x) = layer_output[0, token_pos, :] when input[0, token_pos, :] = x
    """
    safe_kwargs = {}
    if extra_kwargs:
        for k in ("position_embeddings",):
            if k in extra_kwargs:
                safe_kwargs[k] = extra_kwargs[k]

    def f(x_t: torch.Tensor) -> torch.Tensor:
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

def make_cross_token_fn(layer, clean_hidden: torch.Tensor, source_pos: int, target_pos: int,
                        extra_kwargs: Optional[Dict] = None):
    """
    Create a function that perturbs source_pos and reads target_pos output.

    f: R^d → R^d
    f(x_s) = layer_output[0, target_pos, :] when input[0, source_pos, :] = x_s
    """
    safe_kwargs = {}
    if extra_kwargs:
        for k in ("position_embeddings",):
            if k in extra_kwargs:
                safe_kwargs[k] = extra_kwargs[k]

    def f(x_s: torch.Tensor) -> torch.Tensor:
        h = clean_hidden.clone()
        h[0, source_pos, :] = x_s

        if safe_kwargs:
            out = layer(h, **safe_kwargs)
        else:
            out = layer(h)

        if isinstance(out, tuple):
            out = out[0]

        return out[0, target_pos, :]

    return f

def estimate_sigma1_power_iteration(f, dim: int, num_iters: int = 30, device: str = "cpu") -> float:
    """
    Estimate σ₁ of a function f: R^d → R^d using power iteration.

    Args:
        f: Function R^d → R^d (typically takes torch.Tensor, returns torch.Tensor)
        dim: Dimension of input/output
        num_iters: Number of power iteration steps
        device: Device to use

    Returns:
        Estimated σ₁ (largest singular value)
    """
    # Initialize random vector
    v = torch.randn(dim, device=device, dtype=torch.float32)
    v = v / torch.norm(v)

    sigma1_history = []

    for iteration in range(num_iters):
        # Compute J @ v
        with torch.enable_grad():
            v_input = v.detach().clone().requires_grad_(True)
            output = f(v_input)

            if output.dim() > 1:
                output = output.reshape(-1)

            # Compute Jacobian-vector product
            u = torch.zeros_like(output)
            u[:] = 1.0  # Sum all outputs

            output.sum().backward()
            jv = v_input.grad.clone()

        # Compute J^T @ J @ v
        sigma1_est = torch.norm(jv).item()
        sigma1_history.append(sigma1_est)

        # Normalize
        v = jv / (torch.norm(jv) + 1e-10)

    # Return estimate from final iteration
    sigma1 = sigma1_history[-1]
    return sigma1

def analyze_layer_jacobian(layer, clean_hidden: torch.Tensor, layer_idx: int,
                          hidden_dim: int, extra_kwargs: Optional[Dict] = None,
                          device: str = "cpu") -> Dict[str, float]:
    """
    Analyze Jacobian decomposition for a single layer.

    Returns:
        {
            "self_sigma1": σ₁ of J_tt (within-token),
            "cross_sigma1_list": List of σ₁ values for cross-token pairs,
            "cross_sigma1_mean": Mean σ₁ across cross-token pairs,
            "cross_sigma1_std": Std of cross-token σ₁,
            "ratio": cross/self
        }
    """
    results = {}

    # 1. Within-token σ₁
    print(f"  Layer {layer_idx}: Computing within-token σ₁...", flush=True)
    f_self = make_token_local_fn(layer, clean_hidden, TOKEN_POS, extra_kwargs)
    self_sigma1 = estimate_sigma1_power_iteration(f_self, hidden_dim, PI_ITERS, device)
    results["self_sigma1"] = float(self_sigma1)
    print(f"    Within-token σ₁: {self_sigma1:.4f}", flush=True)

    # 2. Cross-token σ₁
    print(f"  Layer {layer_idx}: Computing cross-token σ₁...", flush=True)
    cross_sigma1_list = []

    # Sample K_CROSS source tokens (excluding target token)
    source_positions = [s for s in range(min(K_CROSS + 1, SEQ_LEN)) if s != TOKEN_POS][:K_CROSS]

    for source_idx, source_pos in enumerate(source_positions):
        f_cross = make_cross_token_fn(layer, clean_hidden, source_pos, TOKEN_POS, extra_kwargs)
        cross_sigma1 = estimate_sigma1_power_iteration(f_cross, hidden_dim, PI_ITERS, device)
        cross_sigma1_list.append(float(cross_sigma1))
        print(f"    Cross-token (s={source_pos}→t={TOKEN_POS}): σ₁={cross_sigma1:.4f}", flush=True)

    results["cross_sigma1_list"] = cross_sigma1_list
    results["cross_sigma1_mean"] = float(np.mean(cross_sigma1_list))
    results["cross_sigma1_std"] = float(np.std(cross_sigma1_list))
    results["ratio"] = results["cross_sigma1_mean"] / (results["self_sigma1"] + 1e-10)

    print(f"  Layer {layer_idx}: self={results['self_sigma1']:.4f}, "
          f"cross_mean={results['cross_sigma1_mean']:.4f}, "
          f"ratio={results['ratio']:.4f}", flush=True)

    return results

# =============================================================================
# MODEL LOADING AND LAYER EXTRACTION
# =============================================================================

def load_model(model_id: str, device: str = "cpu"):
    """Load model with eager attention."""
    print(f"Loading {model_id}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        attn_implementation="eager",
        torch_dtype=torch.float32,
        device_map=device if device == "cuda" else None,
    )
    if device == "cpu":
        model = model.to(device)
    disable_efficient_attention(model)
    model.eval()
    return model

def get_layers(model, model_type: str) -> List:
    """Extract layers from model."""
    if model_type == "pythia":
        return model.gpt_neox.layers
    elif model_type == "gpt2":
        return model.transformer.h
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def get_position_embeddings(model, seq_len, dtype=torch.float32):
    """Pre-compute RoPE position embeddings for isolated Pythia layer calls."""
    device = next(model.parameters()).device
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    dummy = torch.zeros(1, seq_len, 1, device=device, dtype=dtype)
    cos, sin = model.gpt_neox.rotary_emb(dummy, position_ids)
    return (cos, sin)

def get_hidden_dim(model, model_type: str) -> int:
    """Get hidden dimension from model."""
    if model_type == "pythia":
        return model.gpt_neox.embed_in.embedding_dim
    elif model_type == "gpt2":
        return model.config.n_embd
    else:
        raise ValueError(f"Unknown model type: {model_type}")

# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

def run_experiment_for_model(model_id: str, n_layers: int, model_type: str,
                            r_ex0: float, results_dir: Path) -> Dict[str, Any]:
    """Run full experiment for a single model."""
    print(f"\n{'='*70}")
    print(f"Model: {model_id} ({n_layers} layers, HG R_ex0={r_ex0})")
    print(f"{'='*70}", flush=True)

    # Check if results exist
    output_file = results_dir / f"{model_id.replace('/', '_')}.json"
    if SKIP_EXISTING and output_file.exists():
        print(f"Results already exist: {output_file}")
        with open(output_file) as f:
            return json.load(f)

    set_seed(SEED)
    start_time = time.time()

    try:
        # Load model
        model = load_model(model_id, DEVICE)
        hidden_dim = get_hidden_dim(model, model_type)
        layers = get_layers(model, model_type)

        print(f"Hidden dimension: {hidden_dim}")
        print(f"Number of layers: {len(layers)}")

        # Generate random input
        print(f"Generating random input (seq_len={SEQ_LEN})...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        per_layer_results = []

        # Forward pass to get clean hidden states
        print("Computing clean forward pass...", flush=True)
        with torch.no_grad():
            for input_idx in range(N_INPUTS):
                # Random token IDs
                token_ids = torch.randint(0, tokenizer.vocab_size, (1, SEQ_LEN), device=DEVICE)

                # Get embeddings
                if hasattr(model, "gpt_neox"):
                    embeddings = model.gpt_neox.embed_in(token_ids)
                elif hasattr(model, "transformer"):
                    embeddings = model.transformer.wte(token_ids)
                else:
                    raise ValueError("Cannot find embedding layer")

                # Forward through each layer
                h = embeddings.float()

                # Pre-compute position embeddings for Pythia
                pos_emb = None
                extra_kwargs = None
                if model_type == "pythia":
                    pos_emb = get_position_embeddings(model, SEQ_LEN, dtype=torch.float32)
                    extra_kwargs = {"position_embeddings": pos_emb}

                for layer_idx, layer in enumerate(layers):
                    print(f"Input {input_idx+1}/{N_INPUTS}, Layer {layer_idx+1}/{len(layers)}...", flush=True)

                    # Layer forward
                    if model_type == "pythia" and pos_emb is not None:
                        h = layer(h, position_embeddings=pos_emb)[0]
                    else:
                        h = layer(h)[0]

                    # Analyze this layer
                    if input_idx == 0:  # Only analyze on first input
                        layer_result = analyze_layer_jacobian(
                            layer, h.detach().clone(), layer_idx, hidden_dim,
                            extra_kwargs=extra_kwargs,
                            device=DEVICE
                        )
                        per_layer_results.append(layer_result)

                    # Memory cleanup
                    if DEVICE == "cuda":
                        torch.cuda.empty_cache()

        # Aggregate results
        self_sigma1_list = [r["self_sigma1"] for r in per_layer_results]
        cross_sigma1_mean_list = [r["cross_sigma1_mean"] for r in per_layer_results]
        ratio_list = [r["ratio"] for r in per_layer_results]

        # Compute R_ex0 analogues
        r_ex0_self = np.mean(self_sigma1_list)
        r_ex0_cross = np.mean(cross_sigma1_mean_list)

        result = {
            "model_id": model_id,
            "n_layers": n_layers,
            "model_type": model_type,
            "r_ex0_reported": r_ex0,
            "hidden_dim": hidden_dim,
            "seq_len": SEQ_LEN,
            "token_pos": TOKEN_POS,
            "k_cross": K_CROSS,
            "per_layer_self_sigma1": self_sigma1_list,
            "per_layer_cross_sigma1_mean": cross_sigma1_mean_list,
            "per_layer_cross_self_ratio": ratio_list,
            "r_ex0_self_avg": float(np.mean(self_sigma1_list)),
            "r_ex0_cross_avg": float(np.mean(cross_sigma1_mean_list)),
            "ratio_avg": float(np.mean(ratio_list)),
            "r_ex0_self_std": float(np.std(self_sigma1_list)),
            "r_ex0_cross_std": float(np.std(cross_sigma1_mean_list)),
        }

        elapsed = time.time() - start_time
        result["elapsed_seconds"] = elapsed

        # Save results
        with open(output_file, "w") as f:
            json.dump(result, f, indent=2)

        print(f"\nResults saved: {output_file}", flush=True)
        print(f"Elapsed time: {elapsed:.1f}s", flush=True)
        print(f"R_ex0 (self): {result['r_ex0_self_avg']:.4f} ± {result['r_ex0_self_std']:.4f}", flush=True)
        print(f"R_ex0 (cross): {result['r_ex0_cross_avg']:.4f} ± {result['r_ex0_cross_std']:.4f}", flush=True)
        print(f"Ratio (cross/self): {result['ratio_avg']:.4f}", flush=True)

        # Cleanup
        del model
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        return result

    except Exception as e:
        print(f"ERROR for {model_id}: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main entry point."""
    print("="*70)
    print("Cross-Token Jacobian Decomposition Experiment")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Sequence length: {SEQ_LEN}")
    print(f"Target token position: {TOKEN_POS}")
    print(f"Cross-token samples: {K_CROSS}")
    print(f"Power iteration steps: {PI_ITERS}")
    print(f"Number of inputs: {N_INPUTS}")
    print(f"Skip existing: {SKIP_EXISTING}")
    print("="*70, flush=True)

    results_dir = setup_results_dir()

    all_results = []

    for model_id, n_layers, model_type, r_ex0 in MODELS:
        result = run_experiment_for_model(model_id, n_layers, model_type, r_ex0, results_dir)
        if result is not None:
            all_results.append(result)

        # Pause between models
        time.sleep(1)

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for result in all_results:
        print(f"\n{result['model_id']}:")
        print(f"  Layers: {result['n_layers']}")
        print(f"  R_ex0 (reported): {result['r_ex0_reported']:.3f}")
        print(f"  R_ex0 (self): {result['r_ex0_self_avg']:.4f}")
        print(f"  R_ex0 (cross): {result['r_ex0_cross_avg']:.4f}")
        print(f"  Ratio (cross/self): {result['ratio_avg']:.4f}")

    print("\n" + "="*70)
    print("All results saved to:", results_dir)
    print("="*70, flush=True)

if __name__ == "__main__":
    # Install dependencies
    import subprocess
    print("Installing dependencies...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "datasets", "transformers", "scipy"],
        check=False
    )

    main()
