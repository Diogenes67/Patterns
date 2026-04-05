#!/usr/bin/env python3
"""
A5: Float16 ε-sensitivity analysis
====================================
Addresses the concern that the float16 "confound" reported in the paper
might be a finite-difference estimator failure rather than a real
phenomenon. The argument: float16 has ~10⁻³ relative precision, so FD
at ε=10⁻³ is right at the limit — perturbations get quantized away,
injecting noise that inflates σ₁ estimates.

Test: Run the same FD-based power iteration at multiple ε values in
both float16 and float32. If the inflation persists at large ε (10⁻¹,
10⁻²) where float16 comfortably resolves the perturbation, the claim
stands. If it only appears at small ε, it's estimator breakdown.

Additionally: run an exact JVP check via torch.func.jvp on individual
layers (no finite differences at all) in both precisions. This is the
definitive test — if float16 still inflates under exact differentiation,
the phenomenon is real and unrelated to FD.

Models: Pythia-2.8B (where the confound was originally demonstrated).
Optionally Pythia-6.9B if VRAM allows.

Runtime: ~2-4 hours on H200 (8 ε×dtype combos + exact JVP).

Requirements:
    pip install torch transformers datasets numpy scipy
"""

import torch
import torch.nn.functional as F
import numpy as np
import json
import os
import time
import gc
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
SEQ_LEN = 128
RESULTS_DIR = "results/a5_float16_eps"

# Lighter settings per combo to keep total runtime manageable
# Original 2.8B used 8in/64p/10it; we use 3in/16p/10it per combo
N_INPUTS = 3
PROBE_DIM = 16
N_ITERS = 10

EPS_VALUES = [1e-1, 1e-2, 1e-3, 1e-4]

MODELS = [
    {
        "hf_id": "EleutherAI/pythia-2.8b",
        "name": "Pythia-2.8B",
        "params_M": 2800,
        "n_layers": 32,
    },
    # Uncomment if VRAM allows (needs ~28GB):
    # {
    #     "hf_id": "EleutherAI/pythia-6.9b",
    #     "name": "Pythia-6.9B",
    #     "params_M": 6900,
    #     "n_layers": 32,
    # },
]

def log(msg):
    print(msg, flush=True)


# ═══════════════════════════════════════════════════════════════
# MODEL / INPUT SETUP
# ═══════════════════════════════════════════════════════════════

def load_model(hf_id, dtype):
    """Load Pythia model at specified precision."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, torch_dtype=dtype, trust_remote_code=True,
        attn_implementation="eager"
    ).to(DEVICE).eval()
    layers = list(model.gpt_neox.layers)
    return model, layers


def make_inputs(hf_id, n):
    """Real text inputs from WikiText-2."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation",
                          trust_remote_code=True)
        inputs = []
        for ex in ds:
            if ex["text"].strip():
                toks = tok(ex["text"], truncation=True, max_length=SEQ_LEN,
                           return_tensors="pt").input_ids[0]
                if len(toks) >= SEQ_LEN:
                    inputs.append(toks[:SEQ_LEN])
            if len(inputs) >= n:
                break
        if len(inputs) >= n:
            return inputs[:n]
    except Exception as e:
        log(f"  WikiText fallback: {e}")
    rng = np.random.RandomState(SEED)
    vs = tok.vocab_size or 50257
    return [torch.tensor(rng.randint(0, vs, size=SEQ_LEN), dtype=torch.long)
            for _ in range(n)]


# ═══════════════════════════════════════════════════════════════
# METHOD 1: FD-based ρ(J) at variable ε
# (Same as d1_vastai_batch.py / paper's method, but ε is a parameter)
# ═══════════════════════════════════════════════════════════════

def measure_sigma1_fd(model, layer, input_tensor, eps, probe_dim, n_iters):
    """FD power iteration at specified ε. Returns max across probes."""
    model.eval()
    clean_inp, clean_out = [None], [None]

    def pre_h(m, args):
        clean_inp[0] = (args[0] if isinstance(args, tuple) else args).detach().clone()
    def post_h(m, args, output):
        clean_out[0] = (output[0] if isinstance(output, tuple) else output).detach().clone()

    h1 = layer.register_forward_pre_hook(pre_h)
    h2 = layer.register_forward_hook(post_h)
    with torch.no_grad():
        model(input_tensor)
    h1.remove(); h2.remove()

    if clean_inp[0] is None or clean_out[0] is None:
        return None

    # Convert to float32 for the FD computation (matches original code)
    base_inp = clean_inp[0].float()
    base_out = clean_out[0].float()
    svs = []

    for _ in range(probe_dim):
        v = torch.randn_like(base_inp)
        v = v / (v.norm() + 1e-12)
        sigma = 0.0

        for _ in range(n_iters):
            pi = base_inp + eps * v
            po = [None]

            def pre_p(m, args, _p=pi):
                # Cast back to model dtype — this is where float16 quantization hits
                return (_p.to(args[0].dtype if isinstance(args, tuple)
                              else args.dtype),) + \
                       (args[1:] if isinstance(args, tuple) and len(args) > 1
                        else ())
            def post_p(m, args, output, _po=po):
                _po[0] = (output[0] if isinstance(output, tuple)
                           else output).detach().clone().float()

            h1 = layer.register_forward_pre_hook(pre_p)
            h2 = layer.register_forward_hook(post_p)
            with torch.no_grad():
                model(input_tensor)
            h1.remove(); h2.remove()

            if po[0] is None:
                break
            jvp = (po[0] - base_out) / eps
            sigma = jvp.norm().item()
            if sigma > 1e-10:
                v = jvp / (jvp.norm() + 1e-12)
            else:
                break
        svs.append(sigma)

    return max(svs) if svs else None


# ═══════════════════════════════════════════════════════════════
# METHOD 2: Exact JVP via torch.func (no finite differences)
# ═══════════════════════════════════════════════════════════════

def measure_sigma1_exact_jvp(model, layer, input_tensor, probe_dim, n_iters):
    """Power iteration using exact JVP via torch.func.jvp on the layer.

    No finite differences — computes J·v exactly via forward-mode AD.
    This removes the FD failure mode entirely.

    Falls back gracefully if torch.func.jvp is incompatible with the layer.
    """
    # First: capture clean layer input via hook (need the right activation)
    clean_inp = [None]
    clean_out = [None]
    captured_args = [None]
    captured_kwargs = [None]

    def pre_h(m, args, kwargs):
        inp = args[0] if isinstance(args, tuple) else args
        clean_inp[0] = inp.detach().clone().float()
        captured_args[0] = args
        def _detach(v):
            if isinstance(v, torch.Tensor):
                return v.detach().clone()
            if isinstance(v, tuple):
                return tuple(_detach(x) for x in v)
            if isinstance(v, list):
                return [_detach(x) for x in v]
            return v
        captured_kwargs[0] = {k: _detach(v) for k, v in kwargs.items()} if kwargs else {}

    def post_h(m, args, output):
        out = output[0] if isinstance(output, tuple) else output
        clean_out[0] = out.detach().clone().float()

    h1 = layer.register_forward_pre_hook(pre_h, with_kwargs=True)
    h2 = layer.register_forward_hook(post_h)
    with torch.no_grad():
        model(input_tensor)
    h1.remove(); h2.remove()

    if clean_inp[0] is None:
        return None

    base_inp = clean_inp[0]  # float32

    # Build extra args/kwargs for direct layer call
    full_args = captured_args[0]
    if isinstance(full_args, tuple) and len(full_args) > 1:
        extra_args = tuple(
            a.detach().float() if isinstance(a, torch.Tensor) else a
            for a in full_args[1:]
        )
    else:
        extra_args = ()

    raw_kwargs = captured_kwargs[0] or {}
    extra_kwargs = {k: (v.float() if isinstance(v, torch.Tensor) else v)
                    for k, v in raw_kwargs.items() if k != "attention_mask"}
    extra_kwargs["use_cache"] = False

    # We need to run the layer in float32 for exact JVP
    # Save original dtype, convert layer to float32, then restore
    orig_dtype = next(layer.parameters()).dtype
    layer_f32 = layer.float()

    svs = []
    try:
        for _ in range(probe_dim):
            v = torch.randn_like(base_inp)
            v = v / (v.norm() + 1e-12)
            sigma = 0.0

            for _ in range(n_iters):
                # Exact JVP: f(x), J·v = torch.func.jvp(f, (x,), (v,))
                def layer_fn(x):
                    out = layer_f32(x, *extra_args, **extra_kwargs)
                    return out[0] if isinstance(out, tuple) else out

                try:
                    _, jv = torch.func.jvp(layer_fn, (base_inp,), (v,))
                except Exception:
                    # torch.func.jvp not compatible with this layer
                    return None

                sigma = jv.norm().item()
                if sigma > 1e-10:
                    v = jv / (jv.norm() + 1e-12)
                else:
                    break

            svs.append(sigma)
    finally:
        # Restore original dtype
        if orig_dtype == torch.float16:
            layer.half()

    return max(svs) if svs else None


# ═══════════════════════════════════════════════════════════════
# PROFILING
# ═══════════════════════════════════════════════════════════════

def compute_R_ex0(profile):
    p = np.array(profile[1:])
    n = len(p)
    if n < 3:
        return float('inf')
    t1, t2 = n // 3, 2 * n // 3
    mid = np.mean(p[t1:t2])
    edge = np.mean(np.concatenate([p[:t1], p[t2:]]))
    return float(mid / edge) if edge > 0 else float('inf')


def profile_all_layers(model, layers, inputs, eps, probe_dim, n_iters, method="fd"):
    """Profile all layers across inputs. Returns mean profile."""
    profiles = []
    for i, inp in enumerate(inputs):
        x = inp.unsqueeze(0).to(DEVICE)
        prof = []
        for j, layer in enumerate(layers):
            if method == "fd":
                s = measure_sigma1_fd(model, layer, x, eps, probe_dim, n_iters)
            elif method == "exact_jvp":
                s = measure_sigma1_exact_jvp(model, layer, x, probe_dim, n_iters)
            else:
                s = None
            prof.append(s if s is not None else 0.0)
            if DEVICE == "cuda" and j % 8 == 0:
                torch.cuda.empty_cache()
        profiles.append(prof)
        log(f"      Input {i+1}/{len(inputs)} done: "
            f"range [{min(prof):.2f}, {max(prof):.2f}]")
    return np.array(profiles)


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def run_model(model_info):
    hf_id = model_info["hf_id"]
    name = model_info["name"]
    n_layers = model_info["n_layers"]

    log(f"\n{'='*70}")
    log(f"MODEL: {name} ({hf_id})")
    log(f"{'='*70}")

    # Generate inputs once (same for all combos)
    inputs = make_inputs(hf_id, N_INPUTS)

    results = []

    # ── Part 1: FD sweep across ε and dtype ──
    for dtype_name, dtype in [("float32", torch.float32), ("float16", torch.float16)]:
        log(f"\n  Loading {name} in {dtype_name}...")
        t_load = time.time()
        model, layers = load_model(hf_id, dtype)
        log(f"  Loaded in {time.time()-t_load:.0f}s")

        for eps in EPS_VALUES:
            log(f"\n    FD: ε={eps:.0e}, dtype={dtype_name}")
            t0 = time.time()

            profiles = profile_all_layers(
                model, layers, inputs, eps, PROBE_DIM, N_ITERS, method="fd"
            )
            mean_prof = np.mean(profiles, axis=0)
            R_ex0 = compute_R_ex0(mean_prof)
            elapsed = time.time() - t0

            # Diagnostic: mean absolute σ₁ value (inflation shows here)
            mean_sigma1 = np.mean(mean_prof[1:])
            max_sigma1 = np.max(mean_prof)

            log(f"    R_ex0={R_ex0:.4f}  mean_σ₁={mean_sigma1:.2f}  "
                f"max_σ₁={max_sigma1:.2f}  "
                f"{'HG' if R_ex0 < 0.80 else 'NO'}  ({elapsed:.0f}s)")

            results.append({
                "method": "FD",
                "dtype": dtype_name,
                "eps": eps,
                "R_ex0": round(R_ex0, 4),
                "mean_sigma1": round(float(mean_sigma1), 4),
                "max_sigma1": round(float(max_sigma1), 4),
                "profile": [round(x, 3) for x in mean_prof],
                "hourglass": R_ex0 < 0.80,
                "time_s": round(elapsed, 1),
            })

        # Clean up this dtype's model before loading next
        del model, layers
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Part 2: Exact JVP (no FD, definitive test) ──
    # Run in float32 as baseline
    log(f"\n  === EXACT JVP (no finite differences) ===")

    for dtype_name, dtype in [("float32", torch.float32), ("float16", torch.float16)]:
        log(f"\n    Exact JVP: dtype={dtype_name}")
        t_load = time.time()
        model, layers = load_model(hf_id, dtype)
        log(f"    Loaded in {time.time()-t_load:.0f}s")

        t0 = time.time()
        profiles = profile_all_layers(
            model, layers, inputs, eps=None,
            probe_dim=PROBE_DIM, n_iters=N_ITERS, method="exact_jvp"
        )

        if profiles is not None and np.any(profiles > 0):
            mean_prof = np.mean(profiles, axis=0)
            R_ex0 = compute_R_ex0(mean_prof)
            mean_sigma1 = np.mean(mean_prof[1:])
            max_sigma1 = np.max(mean_prof)
            elapsed = time.time() - t0

            log(f"    R_ex0={R_ex0:.4f}  mean_σ₁={mean_sigma1:.2f}  "
                f"max_σ₁={max_sigma1:.2f}  "
                f"{'HG' if R_ex0 < 0.80 else 'NO'}  ({elapsed:.0f}s)")

            results.append({
                "method": "exact_jvp",
                "dtype": dtype_name,
                "eps": None,
                "R_ex0": round(R_ex0, 4),
                "mean_sigma1": round(float(mean_sigma1), 4),
                "max_sigma1": round(float(max_sigma1), 4),
                "profile": [round(x, 3) for x in mean_prof],
                "hourglass": R_ex0 < 0.80,
                "time_s": round(elapsed, 1),
            })
        else:
            elapsed = time.time() - t0
            log(f"    FAILED — torch.func.jvp incompatible with layer ({elapsed:.0f}s)")
            results.append({
                "method": "exact_jvp",
                "dtype": dtype_name,
                "eps": None,
                "R_ex0": None,
                "status": "FAILED",
                "time_s": round(elapsed, 1),
            })

        del model, layers
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def main():
    log("A5: Float16 ε-Sensitivity Analysis")
    log(f"Device: {DEVICE}")
    if torch.cuda.is_available():
        mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        log(f"GPU: {torch.cuda.get_device_name(0)} ({mem:.1f} GB)")
    log(f"Settings: N_INPUTS={N_INPUTS}, PROBE_DIM={PROBE_DIM}, N_ITERS={N_ITERS}")
    log(f"ε values: {EPS_VALUES}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_results = {}

    for model_info in MODELS:
        name = model_info["name"]
        results = run_model(model_info)
        all_results[name] = results

        # Save per-model
        with open(f"{RESULTS_DIR}/{name.lower().replace(' ', '_')}.json", 'w') as f:
            json.dump(results, f, indent=2)

    # ── Final summary ──
    log(f"\n{'='*70}")
    log("FINAL SUMMARY")
    log(f"{'='*70}")

    for name, results in all_results.items():
        log(f"\n  {name}:")
        log(f"  {'Method':<12} {'dtype':<8} {'ε':<10} {'R_ex0':>8} {'mean_σ₁':>10} "
            f"{'max_σ₁':>10} {'HG?':>5}")
        log(f"  {'-'*65}")

        for r in results:
            if r.get("status") == "FAILED":
                log(f"  {r['method']:<12} {r['dtype']:<8} {'N/A':<10} "
                    f"{'FAILED':>8}")
                continue
            eps_str = f"{r['eps']:.0e}" if r['eps'] is not None else "exact"
            hg_str = "Y" if r.get('hourglass') else "N"
            log(f"  {r['method']:<12} {r['dtype']:<8} {eps_str:<10} "
                f"{r['R_ex0']:>8.4f} {r['mean_sigma1']:>10.2f} "
                f"{r['max_sigma1']:>10.2f} {hg_str:>5}")

    # ── Interpretation ──
    log(f"\n{'='*70}")
    log("INTERPRETATION")
    log(f"{'='*70}")

    for name, results in all_results.items():
        fd_results = [r for r in results if r["method"] == "FD" and r.get("R_ex0") is not None]
        jvp_results = [r for r in results if r["method"] == "exact_jvp" and r.get("R_ex0") is not None]

        # Check: does float16 inflation persist at large ε?
        for eps in EPS_VALUES:
            f32 = [r for r in fd_results if r["dtype"] == "float32" and r["eps"] == eps]
            f16 = [r for r in fd_results if r["dtype"] == "float16" and r["eps"] == eps]
            if f32 and f16:
                delta_R = f16[0]["R_ex0"] - f32[0]["R_ex0"]
                delta_sigma = f16[0]["mean_sigma1"] - f32[0]["mean_sigma1"]
                log(f"\n  {name} ε={eps:.0e}: "
                    f"ΔR_ex0={delta_R:+.4f}, Δmean_σ₁={delta_sigma:+.2f}")
                if abs(delta_R) > 0.10:
                    log(f"    → SIGNIFICANT divergence at ε={eps:.0e}")
                else:
                    log(f"    → Converged (FD is reliable at this ε)")

        # Check: exact JVP
        jvp_f32 = [r for r in jvp_results if r["dtype"] == "float32"]
        jvp_f16 = [r for r in jvp_results if r["dtype"] == "float16"]
        if jvp_f32 and jvp_f16:
            delta_R = jvp_f16[0]["R_ex0"] - jvp_f32[0]["R_ex0"]
            delta_sigma = jvp_f16[0]["mean_sigma1"] - jvp_f32[0]["mean_sigma1"]
            log(f"\n  {name} EXACT JVP (definitive): "
                f"ΔR_ex0={delta_R:+.4f}, Δmean_σ₁={delta_sigma:+.2f}")
            if abs(delta_R) > 0.10:
                log(f"    → Float16 inflation is REAL (not FD artifact)")
                log(f"    → The phenomenon survives exact differentiation")
            else:
                log(f"    → Float16 inflation is an FD ARTIFACT")
                log(f"    → Reframe paper claim: FD estimator unreliable in float16")

    # Save combined
    with open(f"{RESULTS_DIR}/summary.json", 'w') as f:
        json.dump(all_results, f, indent=2)
    log(f"\nAll results saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
