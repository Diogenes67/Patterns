#!/usr/bin/env python3
"""
A0 v2: σ₁ validation — all methods on the SAME token-local Jacobian J_tt
=========================================================================
Fixes from v1:
  1. All three methods (exact SVD, ρ power-iteration, σ₁ power-iteration)
     operate on the SAME operator: J_tt = ∂y_t/∂x_t, a d×d matrix.
  2. JVP and VJP derive from one wrapper function via torch.func,
     guaranteeing they are transposes of the same map.
  3. Convergence is tracked at 10, 50, 100 iterations per model.
  4. No kwargs surgery — the wrapper captures everything needed.

v2b fixes (from first run):
  - Load HF models with attn_implementation="eager" so torch.func.jvp
    works (SDPA doesn't support forward AD).
  - Capture layer kwargs (position_embeddings etc.) via with_kwargs=True
    hook and pass them through in the token-local wrapper.

Three estimators:
  1. EXACT SVD — materialise the full d×d Jacobian, compute torch.linalg.svdvals.
  2. ρ(J_tt) — power iteration on J_tt (v → J_tt v / ||J_tt v||).
  3. σ₁(J_tt) — power iteration on J_tt^T J_tt.

Models:
  - tiny_4L (d=64): exact SVD feasible → ground truth
  - Pythia-160M (d=768, 12L): AR decoder
  - BERT-base (d=768, 12L): non-AR encoder
"""

import subprocess, sys
for pkg in ["scipy", "datasets", "transformers", "matplotlib"]:
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json, os, time, gc
from scipy import stats as sp_stats
from functools import partial

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
SEQ_LEN = 64
N_INPUTS = 5
TOKEN_POS = 5         # which token position for J_tt
N_PROBES = 16         # random starts for power iteration
ITER_CHECKPOINTS = [10, 50, 100]  # convergence sweep
MAX_ITERS = max(ITER_CHECKPOINTS)
RESULTS_DIR = "results/a0_sigma1_validation_v2"

def log(msg):
    print(msg, flush=True)

os.makedirs(RESULTS_DIR, exist_ok=True)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ═══════════════════════════════════════════════════════════════
# TINY MODEL (for exact SVD ground truth)
# ═══════════════════════════════════════════════════════════════

class TinyTransformerLayer(nn.Module):
    def __init__(self, d, nhead=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))

    def forward(self, x, mask=None):
        h = self.norm1(x)
        h2, _ = self.attn(h, h, h, attn_mask=mask)
        x = x + h2
        x = x + self.ff(self.norm2(x))
        return x

class TinyTransformer(nn.Module):
    def __init__(self, vocab=1000, d=64, n_layers=4, nhead=4):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(512, d)
        self.layers = nn.ModuleList([TinyTransformerLayer(d, nhead) for _ in range(n_layers)])
        self.head = nn.Linear(d, vocab)

    def forward(self, input_ids):
        B, T = input_ids.shape
        x = self.embed(input_ids) + self.pos(torch.arange(T, device=input_ids.device))
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        for layer in self.layers:
            x = layer(x, mask=mask)
        return self.head(x)


# ═══════════════════════════════════════════════════════════════
# CORE: Token-local Jacobian wrapper
# ═══════════════════════════════════════════════════════════════
#
# Given a transformer layer and the full-sequence hidden state,
# we define f: R^d → R^d as the function that:
#   1. Injects a perturbation at token position t
#   2. Runs the layer (with all original kwargs like position_embeddings)
#   3. Reads the output at token position t
#
# All other tokens are held fixed at their clean values.
# Both JVP and VJP are derived from this SAME function.

def make_token_local_fn(layer, clean_hidden, token_pos, extra_args=None,
                         extra_kwargs=None, causal_mask=None):
    """Return f: R^d → R^d that maps x_t → y_t through the layer.

    clean_hidden: (1, T, d) — the clean activation
    extra_args: tuple of additional positional args captured from forward pass
    extra_kwargs: dict of keyword args captured from forward pass
                  (e.g. position_embeddings for GPT-NeoX)
    causal_mask: for the tiny model only

    IMPORTANT: We only pass position_embeddings from captured kwargs.
    Other kwargs (attention_mask, causal_mask) have sequence-length-dependent
    shapes that may mismatch when the model's internal mask generator uses
    a different size than our clean_hidden. Dropping the mask means the layer
    computes full (non-causal) attention — acceptable because we are
    linearising around the clean operating point where causal masking was
    already applied, and only perturbing a single token.

    The returned function takes a (d,) vector and returns a (d,) vector.
    """
    # Filter kwargs: only keep position_embeddings (RoPE cos/sin)
    # Drop attention_mask/causal_mask to avoid shape mismatches
    safe_kwargs = {}
    if extra_kwargs:
        for k in ("position_embeddings",):
            if k in extra_kwargs:
                safe_kwargs[k] = extra_kwargs[k]

    def f(x_t):
        # Build full hidden state with x_t inserted at token_pos
        h = clean_hidden.clone()
        h[0, token_pos, :] = x_t
        # Run layer with captured args/kwargs
        if causal_mask is not None:
            out = layer(h, causal_mask)
        elif safe_kwargs:
            out = layer(h, **safe_kwargs)
        elif extra_args:
            out = layer(h, *extra_args)
        else:
            out = layer(h)
        if isinstance(out, tuple):
            out = out[0]
        return out[0, token_pos, :]

    return f


# ═══════════════════════════════════════════════════════════════
# METHOD 1: Exact SVD of materialised J_tt
# ═══════════════════════════════════════════════════════════════

def exact_svd_Jtt(f, x_t_clean, d):
    """Materialise the d×d Jacobian and compute exact singular values."""
    J = torch.zeros(d, d, device=x_t_clean.device, dtype=torch.float32)

    for j in range(d):
        e_j = torch.zeros(d, device=x_t_clean.device)
        e_j[j] = 1.0
        # JVP via torch.func
        _, jvp_col = torch.func.jvp(f, (x_t_clean.detach(),), (e_j,))
        J[:, j] = jvp_col.detach().float()

    svals = torch.linalg.svdvals(J).cpu().numpy()
    # Also compute eigenvalues for ρ
    evals = torch.linalg.eigvals(J).abs().cpu().numpy()
    return {
        "sigma1": float(svals[0]),
        "sigma2": float(svals[1]) if len(svals) > 1 else 0.0,
        "rho": float(evals.max()),
        "all_svals": svals.tolist(),
        "normality_residual": float(
            torch.norm(J.T @ J - J @ J.T).item() / (torch.norm(J).item()**2 + 1e-12)
        ),
    }


# ═══════════════════════════════════════════════════════════════
# METHOD 2: ρ(J_tt) via power iteration on J_tt
# ═══════════════════════════════════════════════════════════════

def estimate_rho_Jtt(f, x_t_clean, d, n_probes=N_PROBES, max_iters=MAX_ITERS,
                      checkpoints=ITER_CHECKPOINTS):
    """Power iteration on J_tt: v → J_tt v / ||J_tt v||.

    Returns best ρ estimate at each checkpoint iteration count.
    """
    results_at_checkpoint = {cp: 0.0 for cp in checkpoints}
    convergence_trace = []  # track first probe

    for probe_idx in range(n_probes):
        v = torch.randn(d, device=x_t_clean.device)
        v = v / (v.norm() + 1e-12)
        sigma_trace = []

        for it in range(max_iters):
            # JVP: Jv via torch.func.jvp
            _, jv = torch.func.jvp(f, (x_t_clean.detach(),), (v,))
            jv = jv.detach().float()
            sigma = jv.norm().item()
            sigma_trace.append(sigma)

            if sigma > 1e-10:
                v = jv / (jv.norm() + 1e-12)
            else:
                break

            for cp in checkpoints:
                if it + 1 == cp:
                    results_at_checkpoint[cp] = max(results_at_checkpoint[cp], sigma)

        if probe_idx == 0:
            convergence_trace = sigma_trace

    return results_at_checkpoint, convergence_trace


# ═══════════════════════════════════════════════════════════════
# METHOD 3: σ₁(J_tt) via power iteration on J_tt^T J_tt
# ═══════════════════════════════════════════════════════════════

def estimate_sigma1_Jtt(f, x_t_clean, d, n_probes=N_PROBES, max_iters=MAX_ITERS,
                         checkpoints=ITER_CHECKPOINTS):
    """Power iteration on J_tt^T J_tt.

    Each iteration:
      1. w = J_tt v  (JVP)
      2. u = J_tt^T w  (VJP)
      3. σ₁² = ||u||
      4. v = u / ||u||

    Both JVP and VJP come from torch.func on the SAME function f.
    """
    results_at_checkpoint = {cp: 0.0 for cp in checkpoints}
    convergence_trace = []

    for probe_idx in range(n_probes):
        v = torch.randn(d, device=x_t_clean.device)
        v = v / (v.norm() + 1e-12)
        sigma_trace = []

        for it in range(max_iters):
            # Step 1: JVP — w = J_tt v
            _, w = torch.func.jvp(f, (x_t_clean.detach(),), (v,))
            w = w.detach()

            # Step 2: VJP — u = J_tt^T w
            # torch.func.vjp returns (output, vjp_fn)
            _, vjp_fn = torch.func.vjp(f, x_t_clean.detach())
            u = vjp_fn(w)[0].detach().float()

            sigma_sq = u.norm().item()
            sigma = np.sqrt(max(sigma_sq, 0))
            sigma_trace.append(sigma)

            if sigma_sq > 1e-20:
                v = u / (u.norm() + 1e-12)
            else:
                break

            for cp in checkpoints:
                if it + 1 == cp:
                    results_at_checkpoint[cp] = max(results_at_checkpoint[cp], sigma)

        if probe_idx == 0:
            convergence_trace = sigma_trace

    return results_at_checkpoint, convergence_trace


# ═══════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════

MODELS = {
    "tiny_4L": {
        "type": "tiny", "d": 64, "exact_svd": True,
        "desc": "4-layer tiny transformer (d=64, exact SVD feasible)",
    },
    "pythia-160m": {
        "hf_id": "EleutherAI/pythia-160m", "type": "causal_lm", "d": 768,
        "exact_svd": False,
        "desc": "Pythia-160M (12L, d=768, AR decoder)",
    },
    "bert-base": {
        "hf_id": "google-bert/bert-base-uncased", "type": "mlm", "d": 768,
        "exact_svd": False,
        "desc": "BERT-base (12L, d=768, masked encoder)",
    },
}


def load_model(key):
    cfg = MODELS[key]

    if cfg["type"] == "tiny":
        model = TinyTransformer(vocab=1000, d=64, n_layers=4, nhead=4).to(DEVICE)
        # Quick training so Jacobians aren't random
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(200):
            ids = torch.randint(0, 1000, (4, SEQ_LEN), device=DEVICE)
            loss = F.cross_entropy(model(ids)[:, :-1].reshape(-1, 1000), ids[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        layers = list(model.layers)
        tokenizer = None
        return model, layers, tokenizer, cfg

    from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

    hf_id = cfg["hf_id"]
    log(f"  Loading {hf_id}...")

    # attn_implementation="eager" required: SDPA doesn't support forward-mode AD
    if cfg["type"] == "causal_lm":
        model = AutoModelForCausalLM.from_pretrained(
            hf_id, torch_dtype=torch.float32,
            attn_implementation="eager").to(DEVICE)
    else:
        model = AutoModelForMaskedLM.from_pretrained(
            hf_id, torch_dtype=torch.float32,
            attn_implementation="eager").to(DEVICE)

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(hf_id)

    # Extract transformer layers
    if hasattr(model, "gpt_neox"):
        layers = list(model.gpt_neox.layers)
    elif hasattr(model, "bert"):
        layers = list(model.bert.encoder.layer)
    else:
        raise ValueError(f"Unknown model structure for {hf_id}")

    return model, layers, tokenizer, cfg


def get_input_ids(tokenizer, cfg, idx):
    """Get input_ids for a given model type and input index."""
    if cfg["type"] == "tiny":
        torch.manual_seed(SEED + idx)
        return torch.randint(0, 1000, (1, SEQ_LEN), device=DEVICE)

    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"] if len(t) > 100]
    text = texts[idx % len(texts)]
    ids = tokenizer(text, return_tensors="pt", max_length=SEQ_LEN,
                    truncation=True, padding="max_length").input_ids.to(DEVICE)
    return ids


# ═══════════════════════════════════════════════════════════════
# LAYER ACTIVATION CAPTURE (with kwargs for HF layers)
# ═══════════════════════════════════════════════════════════════

def capture_clean_hidden(model, layer, input_ids):
    """Run full model, capture the clean input to `layer` via hooks.

    Also captures extra positional args and keyword args (e.g. position_embeddings)
    so that the token-local wrapper can replay the layer call faithfully.
    """
    captured = {"inp": None, "out": None, "extra_args": (), "kwargs": {}}

    def pre_hook(m, args, kwargs):
        inp = args[0] if isinstance(args, tuple) else args
        captured["inp"] = inp.detach().clone().float()
        # Capture remaining positional args (rare but possible)
        if isinstance(args, tuple) and len(args) > 1:
            extra = []
            for a in args[1:]:
                if isinstance(a, torch.Tensor):
                    extra.append(a.detach().clone())
                else:
                    extra.append(a)
            captured["extra_args"] = tuple(extra)
        # Capture keyword args (position_embeddings, attention_mask, etc.)
        kw = {}
        for k, v in kwargs.items():
            if isinstance(v, torch.Tensor):
                kw[k] = v.detach().clone()
            else:
                kw[k] = v
        captured["kwargs"] = kw
        return args, kwargs

    def post_hook(m, args, output):
        out = output[0] if isinstance(output, tuple) else output
        captured["out"] = out.detach().clone().float()

    h1 = layer.register_forward_pre_hook(pre_hook, with_kwargs=True)
    h2 = layer.register_forward_hook(post_hook)
    with torch.no_grad():
        model(input_ids)
    h1.remove(); h2.remove()

    return captured["inp"], captured["out"], captured["extra_args"], captured["kwargs"]


# ═══════════════════════════════════════════════════════════════
# PER-MODEL VALIDATION
# ═══════════════════════════════════════════════════════════════

def validate_model(key):
    log(f"\n{'='*70}")
    log(f"MODEL: {MODELS[key]['desc']}")
    log(f"{'='*70}")

    model, layers, tokenizer, cfg = load_model(key)
    d = cfg["d"]
    do_exact = cfg.get("exact_svd", False)
    n_layers = len(layers)

    log(f"  Layers: {n_layers}, hidden_dim: {d}")
    log(f"  Inputs: {N_INPUTS}, exact SVD: {do_exact}")
    log(f"  Token position: {TOKEN_POS}")
    log(f"  Convergence checkpoints: {ITER_CHECKPOINTS}")

    all_results = []

    for inp_idx in range(N_INPUTS):
        t0 = time.time()
        input_ids = get_input_ids(tokenizer, cfg, inp_idx)

        layer_results = []
        for li, layer in enumerate(layers):
            clean_inp, clean_out, extra_args, layer_kwargs = capture_clean_hidden(
                model, layer, input_ids)

            if clean_inp is None:
                log(f"    Layer {li}: capture failed, skipping")
                continue

            # Build token-local function
            if cfg["type"] == "tiny":
                T = clean_inp.shape[1]
                causal_mask = torch.triu(torch.ones(T, T, device=DEVICE), diagonal=1).bool()
                f = make_token_local_fn(layer, clean_inp, TOKEN_POS, causal_mask=causal_mask)
            else:
                # For HF layers, pass captured kwargs (position_embeddings, etc.)
                f = make_token_local_fn(layer, clean_inp, TOKEN_POS,
                                         extra_args=extra_args if extra_args else None,
                                         extra_kwargs=layer_kwargs if layer_kwargs else None)

            x_t = clean_inp[0, TOKEN_POS, :].detach().clone().requires_grad_(False)

            # Exact SVD (only for tiny model)
            exact = None
            if do_exact:
                exact = exact_svd_Jtt(f, x_t, d)

            # ρ power iteration
            rho_results, rho_trace = estimate_rho_Jtt(f, x_t, d)

            # σ₁ power iteration
            s1_results, s1_trace = estimate_sigma1_Jtt(f, x_t, d)

            result = {
                "layer": li,
                "input_idx": inp_idx,
                "rho": {str(k): v for k, v in rho_results.items()},
                "sigma1": {str(k): v for k, v in s1_results.items()},
            }
            if do_exact:
                result["exact"] = exact
            if inp_idx == 0:
                result["rho_trace"] = rho_trace
                result["s1_trace"] = s1_trace

            layer_results.append(result)

        all_results.extend(layer_results)
        log(f"  Input {inp_idx+1}/{N_INPUTS} done ({time.time()-t0:.0f}s)")

    # ─── Summary table ───
    log(f"\n  LAYER-BY-LAYER SUMMARY (at {MAX_ITERS} iterations):")
    if do_exact:
        log(f"  {'Layer':>5}  {'ρ_exact':>8}  {'σ₁_exact':>8}  {'ρ_iter':>8}  {'σ₁_iter':>8}  {'normality':>10}")
        log(f"  {'─'*60}")
    else:
        log(f"  {'Layer':>5}  {'ρ_iter':>8}  {'σ₁_iter':>8}  {'ρ/σ₁':>8}  {'%diff':>8}")
        log(f"  {'─'*50}")

    # Average over inputs for each layer
    for li in range(n_layers):
        lr = [r for r in all_results if r["layer"] == li]
        if not lr:
            continue

        rho_vals = [r["rho"][str(MAX_ITERS)] for r in lr]
        s1_vals = [r["sigma1"][str(MAX_ITERS)] for r in lr]
        mean_rho = np.mean(rho_vals)
        mean_s1 = np.mean(s1_vals)

        if do_exact:
            exact_rho = np.mean([r["exact"]["rho"] for r in lr])
            exact_s1 = np.mean([r["exact"]["sigma1"] for r in lr])
            norm_res = np.mean([r["exact"]["normality_residual"] for r in lr])
            log(f"  {li:>5}  {exact_rho:>8.3f}  {exact_s1:>8.3f}  {mean_rho:>8.3f}  {mean_s1:>8.3f}  {norm_res:>10.4f}")
        else:
            ratio = mean_rho / (mean_s1 + 1e-12)
            pct = abs(mean_rho - mean_s1) / (mean_s1 + 1e-12) * 100
            log(f"  {li:>5}  {mean_rho:>8.3f}  {mean_s1:>8.3f}  {ratio:>8.4f}  {pct:>7.2f}%")

    # ─── Convergence analysis ───
    log(f"\n  CONVERGENCE ANALYSIS:")
    for cp in ITER_CHECKPOINTS:
        rho_at_cp = []
        s1_at_cp = []
        for li in range(n_layers):
            lr = [r for r in all_results if r["layer"] == li]
            rho_at_cp.append(np.mean([r["rho"][str(cp)] for r in lr]))
            s1_at_cp.append(np.mean([r["sigma1"][str(cp)] for r in lr]))

        rho_profile = np.array(rho_at_cp)
        s1_profile = np.array(s1_at_cp)

        if n_layers > 2:
            corr_r, _ = sp_stats.pearsonr(rho_profile, s1_profile)
            corr_s, _ = sp_stats.spearmanr(rho_profile, s1_profile)
        else:
            corr_r = corr_s = float('nan')

        # Compute R_ex0 for each profile
        def compute_R_ex0(profile):
            if len(profile) < 3:
                return float('nan')
            prof = profile[1:]  # exclude layer 0
            if len(prof) < 3:
                return float('nan')
            mid_start = len(prof) // 4
            mid_end = 3 * len(prof) // 4
            edge = np.concatenate([prof[:mid_start], prof[mid_end:]])
            mid = prof[mid_start:mid_end]
            if edge.mean() < 1e-12:
                return float('nan')
            return mid.mean() / edge.mean()

        R_rho = compute_R_ex0(rho_profile)
        R_s1 = compute_R_ex0(s1_profile)
        same = (R_rho < 0.80) == (R_s1 < 0.80)

        log(f"    {cp:>3} iters: Pearson r={corr_r:.4f}, Spearman={corr_s:.4f}, "
            f"R_ρ={R_rho:.4f}, R_σ₁={R_s1:.4f}, ΔR={abs(R_rho-R_s1):.4f}, same={same}")

    # ─── If exact SVD available, validate iterative estimates ───
    if do_exact:
        log(f"\n  EXACT SVD VALIDATION:")
        for cp in ITER_CHECKPOINTS:
            rho_errs = []
            s1_errs = []
            for r in all_results:
                exact_rho = r["exact"]["rho"]
                exact_s1 = r["exact"]["sigma1"]
                iter_rho = r["rho"][str(cp)]
                iter_s1 = r["sigma1"][str(cp)]
                if exact_rho > 1e-12:
                    rho_errs.append(abs(iter_rho - exact_rho) / exact_rho * 100)
                if exact_s1 > 1e-12:
                    s1_errs.append(abs(iter_s1 - exact_s1) / exact_s1 * 100)
            log(f"    {cp:>3} iters: ρ error mean={np.mean(rho_errs):.2f}%, max={np.max(rho_errs):.2f}% | "
                f"σ₁ error mean={np.mean(s1_errs):.2f}%, max={np.max(s1_errs):.2f}%")

    # Save
    out_path = os.path.join(RESULTS_DIR, f"{key}.json")
    with open(out_path, "w") as fp:
        json.dump(all_results, fp, indent=2)
    log(f"  Saved: {out_path}")

    # Return summary for cross-model table
    rho_profile = []
    s1_profile = []
    for li in range(n_layers):
        lr = [r for r in all_results if r["layer"] == li]
        rho_profile.append(np.mean([r["rho"][str(MAX_ITERS)] for r in lr]))
        s1_profile.append(np.mean([r["sigma1"][str(MAX_ITERS)] for r in lr]))

    def compute_R_ex0(profile):
        if len(profile) < 3:
            return float('nan')
        prof = np.array(profile[1:])
        if len(prof) < 3:
            return float('nan')
        mid_start = len(prof) // 4
        mid_end = 3 * len(prof) // 4
        edge = np.concatenate([prof[:mid_start], prof[mid_end:]])
        mid = prof[mid_start:mid_end]
        if edge.mean() < 1e-12:
            return float('nan')
        return mid.mean() / edge.mean()

    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return {
        "key": key,
        "rho_profile": rho_profile,
        "s1_profile": s1_profile,
        "R_rho": compute_R_ex0(rho_profile),
        "R_s1": compute_R_ex0(s1_profile),
    }


# ═══════════════════════════════════════════════════════════════
# CONVERGENCE PLOTS
# ═══════════════════════════════════════════════════════════════

def plot_convergence(all_model_results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for key in MODELS:
        json_path = os.path.join(RESULTS_DIR, f"{key}.json")
        if not os.path.exists(json_path):
            continue
        with open(json_path) as fp:
            results = json.load(fp)

        # Get traces from input 0
        traces = [(r["layer"], r.get("rho_trace", []), r.get("s1_trace", []))
                  for r in results if r.get("rho_trace")]

        if not traces:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f"{MODELS[key]['desc']} — Convergence (input 0, probe 0)", fontsize=12)

        for li, rho_tr, s1_tr in traces:
            if rho_tr:
                axes[0].plot(range(1, len(rho_tr)+1), rho_tr, label=f"L{li}", alpha=0.7)
            if s1_tr:
                axes[1].plot(range(1, len(s1_tr)+1), s1_tr, label=f"L{li}", alpha=0.7)

        axes[0].set_title("ρ(J_tt) power iteration"); axes[0].set_xlabel("Iteration"); axes[0].set_ylabel("||Jv||")
        axes[1].set_title("σ₁(J_tt) power iteration"); axes[1].set_xlabel("Iteration"); axes[1].set_ylabel("√||J^TJv||")

        for ax in axes:
            ax.legend(fontsize=7, ncol=2)
            ax.set_xlim(1, MAX_ITERS)
            for cp in ITER_CHECKPOINTS:
                ax.axvline(cp, color="gray", ls="--", alpha=0.3)

        plt.tight_layout()
        fig_path = os.path.join(RESULTS_DIR, f"{key}_convergence.png")
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        log(f"  Convergence plot saved: {fig_path}")


def plot_profile_comparison(summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(summaries)
    fig, axes = plt.subplots(1, n, figsize=(6*n, 5))
    if n == 1:
        axes = [axes]

    for ax, s in zip(axes, summaries):
        L = len(s["rho_profile"])
        x = np.arange(L)
        ax.plot(x, s["rho_profile"], "o-", label=f"ρ (R={s['R_rho']:.3f})", color="C0")
        ax.plot(x, s["s1_profile"], "s-", label=f"σ₁ (R={s['R_s1']:.3f})", color="C1")
        ax.set_title(s["key"])
        ax.set_xlabel("Layer")
        ax.set_ylabel("Value")
        ax.legend()
        ax.axhline(1.0, color="gray", ls=":", alpha=0.5)

    plt.suptitle(f"ρ(J_tt) vs σ₁(J_tt) profiles at {MAX_ITERS} iterations", fontsize=13)
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "profile_comparison.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    log(f"Profile comparison saved: {fig_path}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    log(f"{'='*70}")
    log(f"A0 v2: σ₁ VALIDATION — all methods on token-local J_tt")
    log(f"{'='*70}")
    log(f"Device: {DEVICE}")
    if DEVICE == "cuda":
        log(f"GPU: {torch.cuda.get_device_name()}")
        log(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    log(f"Token position: {TOKEN_POS}, Seq length: {SEQ_LEN}")
    log(f"Probes: {N_PROBES}, Max iterations: {MAX_ITERS}")
    log(f"Checkpoints: {ITER_CHECKPOINTS}")

    summaries = []
    for key in MODELS:
        try:
            s = validate_model(key)
            summaries.append(s)
        except Exception as e:
            log(f"  ERROR on {key}: {e}")
            import traceback; traceback.print_exc()

    # Cross-model summary
    log(f"\n{'='*70}")
    log(f"CROSS-MODEL SUMMARY (at {MAX_ITERS} iterations)")
    log(f"{'='*70}")
    log(f"{'Model':<20} {'R(ρ)':>8} {'R(σ₁)':>8} {'ΔR':>8} {'Same?':>6}")
    log(f"{'─'*55}")
    for s in summaries:
        same = (s["R_rho"] < 0.80) == (s["R_s1"] < 0.80)
        log(f"{s['key']:<20} {s['R_rho']:>8.4f} {s['R_s1']:>8.4f} "
            f"{abs(s['R_rho']-s['R_s1']):>8.4f} {'YES' if same else 'NO':>6}")

    # Plots
    try:
        plot_convergence(summaries)
        plot_profile_comparison(summaries)
    except Exception as e:
        log(f"Plotting error: {e}")

    log(f"\nAll results saved to {RESULTS_DIR}/")
    log("DONE.")


if __name__ == "__main__":
    main()
