"""
D1: Census Profiling — A100 batch (ViT, DINOv2, Pythia-12b, Llama-2-7b)
====================================================================
Paste into A100 Colab cell, run.

Order: small vision models first (~minutes each), then big decoders.
"""

import subprocess, sys
for pkg in ["datasets", "transformers", "scipy", "timm"]:
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

import os
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")  # set your own token

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
import time
import gc

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
SEQ_LEN = 128
TOKEN_POS = 5
N_INPUTS = 10
PROBE_DIM = 16
PI_ITERS = 50
SKIP_EXISTING = True
MAX_PARAMS_M = 15000

for _d in ["/workspace", "/root", "/tmp"]:
    if os.path.isdir(_d):
        os.chdir(_d)
        break
RESULTS_DIR = "results/d1_census_profiles"
os.makedirs(RESULTS_DIR, exist_ok=True)
print(f"Working directory: {os.getcwd()}")


def log(msg):
    print(msg, flush=True)


CENSUS = [
    # Vision — small, fast, scientifically interesting (both flipped between old/new measure)
    {"hf_id": "google/vit-base-patch16-224",  "family": "vision",  "subfamily": "vit",    "params_M": 86,    "n_layers": 12, "d_model": 768,  "objective": "supervised", "modality": "vision"},
    {"hf_id": "facebook/dinov2-base",         "family": "vision",  "subfamily": "dinov2", "params_M": 86,    "n_layers": 12, "d_model": 768,  "objective": "self_supervised", "modality": "vision"},
    # Pythia-12b — completes the scale series
    {"hf_id": "EleutherAI/pythia-12b",        "family": "decoder", "subfamily": "pythia", "params_M": 12000, "n_layers": 36, "d_model": 5120, "objective": "AR", "modality": "text"},
    # Llama-2-7b — tests GQA hypothesis (needs HF_TOKEN, set above)
    {"hf_id": "meta-llama/Llama-2-7b-hf",    "family": "decoder", "subfamily": "llama",  "params_M": 7000,  "n_layers": 32, "d_model": 4096, "objective": "AR", "modality": "text"},
]

log(f"Census: {len(CENSUS)} models")


# ═══════════════════════════════════════════════════════════════
# MODEL LOADING + LAYER EXTRACTION
# ═══════════════════════════════════════════════════════════════

def load_model_and_layers(entry):
    from transformers import (AutoModelForCausalLM, AutoModelForImageClassification, AutoConfig)

    hf_id = entry["hf_id"]
    family = entry["family"]
    sub = entry["subfamily"]
    params_M = entry["params_M"]
    dtype = torch.float32
    log(f"  Loading {hf_id} ({params_M}M params, dtype={dtype})...")

    try:
        if family == "decoder":
            model = AutoModelForCausalLM.from_pretrained(
                hf_id, torch_dtype=dtype, attn_implementation="eager",
                trust_remote_code=True).to(DEVICE).eval()
            if sub == "pythia":
                layers = list(model.gpt_neox.layers)
            elif sub in ("llama", "mistral", "qwen"):
                layers = list(model.model.layers)
            else:
                layers = _find_layers(model)

        elif family == "vision":
            model = AutoModelForImageClassification.from_pretrained(
                hf_id, torch_dtype=dtype, attn_implementation="eager",
                trust_remote_code=True).to(DEVICE).eval()
            if sub == "vit":
                layers = list(model.vit.encoder.layer)
            elif sub == "dinov2":
                # DINOv2 uses AutoModelForImageClassification → model.dinov2.encoder.layer
                if hasattr(model, "dinov2"):
                    layers = list(model.dinov2.encoder.layer)
                else:
                    layers = _find_layers(model)
            else:
                layers = _find_layers(model)
        else:
            log(f"  WARNING: unknown family {family}")
            return None, None

    except Exception as e:
        log(f"  FAILED to load {hf_id}: {e}")
        import traceback
        traceback.print_exc()
        return None, None

    log(f"  Loaded: {len(layers)} layers")
    return model, layers


def _find_layers(model):
    for name, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) > 2:
            log(f"  Auto-detected layers at: {name} ({len(module)} modules)")
            return list(module)
    return []


# ═══════════════════════════════════════════════════════════════
# INPUT GENERATION
# ═══════════════════════════════════════════════════════════════

def make_inputs(entry, n):
    rng = np.random.RandomState(SEED)

    if entry["modality"] == "vision":
        from PIL import Image
        from transformers import AutoImageProcessor
        proc = AutoImageProcessor.from_pretrained(entry["hf_id"])
        inputs = []
        for _ in range(n):
            img = Image.fromarray(rng.randint(0, 256, (224, 224, 3), dtype=np.uint8))
            pixel_values = proc(images=img, return_tensors="pt")["pixel_values"][0]
            inputs.append(pixel_values)
        return inputs, "vision"

    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(entry["hf_id"], trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        vocab_size = tok.vocab_size or 50257
        try:
            from datasets import load_dataset
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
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
                return inputs[:n], "text"
        except Exception:
            pass

        inputs = [torch.tensor(rng.randint(0, vocab_size, size=SEQ_LEN),
                  dtype=torch.long) for _ in range(n)]
        return inputs, "text"


# ═══════════════════════════════════════════════════════════════
# TOKEN-LOCAL JACOBIAN σ₁ (JVP + VJP power iteration)
# ═══════════════════════════════════════════════════════════════

def make_token_local_fn(layer, clean_hidden, token_pos, extra_kwargs=None):
    safe_kwargs = {}
    if extra_kwargs:
        for k in ("position_embeddings", "position_bias", "encoder_attention_mask", "attention_mask"):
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
    best_sigma1 = 0.0
    for probe_idx in range(n_probes):
        v = torch.randn(d, device=x_t_clean.device, dtype=torch.float32)
        v = v / (v.norm() + 1e-12)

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


# ═══════════════════════════════════════════════════════════════
# PROFILER
# ═══════════════════════════════════════════════════════════════

def profile_model(model, layers, inputs, input_type="text"):
    model.eval()
    n_layers = len(layers)
    all_profiles = []

    for inp_idx, inp in enumerate(inputs):
        input_tensor = inp.unsqueeze(0).to(DEVICE)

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
                if input_type == "vision":
                    model(pixel_values=input_tensor)
                else:
                    model(input_tensor)
        except Exception as e:
            log(f"    Forward failed on input {inp_idx}: {e}")
            for h in hooks:
                h.remove()
            continue

        for h in hooks:
            h.remove()

        profile = []
        for layer_idx in range(n_layers):
            layer_input = captured[layer_idx]
            if layer_input is None:
                profile.append(0.0)
                continue

            layer_mod = layers[layer_idx]
            d = layer_input.shape[-1]
            T = layer_input.shape[1]
            tp = min(TOKEN_POS, T - 1)

            try:
                kw = captured_kwargs[layer_idx] if captured_kwargs[layer_idx] else None
                f = make_token_local_fn(layer_mod, layer_input, tp, extra_kwargs=kw)
                x_t = layer_input[0, tp, :].detach().clone().float()
                sigma1 = estimate_sigma1_token_local(f, x_t, d)
            except Exception as e:
                import traceback
                tb = traceback.format_exc().strip().split('\n')[-3:]
                log(f"    Layer {layer_idx} σ₁ failed: {e}")
                for line in tb:
                    log(f"      {line}")
                sigma1 = 0.0

            profile.append(sigma1)

        if len(profile) == n_layers:
            all_profiles.append(profile)
            log(f"    Input {inp_idx+1}/{len(inputs)} done")

    if not all_profiles:
        return None, None

    mean_profile = np.mean(all_profiles, axis=0)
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
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    log(f"{'='*70}")
    log("D1 CENSUS: A100 batch — ViT, DINOv2, Pythia-12b, Llama-2-7b")
    log(f"{'='*70}")
    log(f"Device: {DEVICE}")
    if DEVICE == "cuda":
        log(f"GPU: {torch.cuda.get_device_name()}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        log(f"VRAM: {vram:.1f} GB")
    log(f"Models: {len(CENSUS)}")
    log(f"Inputs per model: {N_INPUTS}")

    all_results = []
    failed = []

    for i, entry in enumerate(CENSUS):
        hf_id = entry["hf_id"]
        safe_name = hf_id.replace("/", "_")
        out_path = os.path.join(RESULTS_DIR, f"{safe_name}.json")

        log(f"\n[{i+1}/{len(CENSUS)}] {hf_id}")

        if SKIP_EXISTING and os.path.exists(out_path):
            try:
                result = json.load(open(out_path))
                if result.get("R_ex0") == float('inf') or all(s == 0 for s in result.get("mean_profile", [])):
                    log(f"  Previous result was all-zeros — re-running")
                else:
                    log(f"  Skipping (exists)")
                    all_results.append(result)
                    continue
            except Exception:
                pass

        if entry["params_M"] > MAX_PARAMS_M:
            log(f"  Skipping (>{MAX_PARAMS_M}M params)")
            continue

        t0 = time.time()

        model, layers = load_model_and_layers(entry)
        if model is None or not layers:
            failed.append(hf_id)
            import shutil
            cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
            if os.path.isdir(cache_dir):
                shutil.rmtree(cache_dir, ignore_errors=True)
                os.makedirs(cache_dir, exist_ok=True)
            continue

        inputs, input_type = make_inputs(entry, N_INPUTS)

        mean_profile, all_profiles = profile_model(model, layers, inputs, input_type)

        if mean_profile is None:
            log(f"  FAILED: no successful profiles")
            failed.append(hf_id)
            del model
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            import shutil
            cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
            if os.path.isdir(cache_dir):
                shutil.rmtree(cache_dir, ignore_errors=True)
                os.makedirs(cache_dir, exist_ok=True)
            continue

        R = compute_R(mean_profile)
        R_ex0 = compute_R_ex0(mean_profile)
        elapsed = time.time() - t0

        result = {
            "hf_id": hf_id,
            "family": entry["family"],
            "subfamily": entry["subfamily"],
            "params_M": entry["params_M"],
            "n_layers": entry["n_layers"],
            "d_model": entry["d_model"],
            "objective": entry["objective"],
            "modality": entry["modality"],
            "mean_profile": mean_profile.tolist(),
            "R": R,
            "R_ex0": R_ex0,
            "hourglass": R_ex0 < 0.80,
            "n_inputs_used": len(all_profiles),
            "all_profiles": [p for p in all_profiles],
            "elapsed_seconds": elapsed,
        }

        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

        log(f"\n  ══════════════════════════════════════")
        log(f"  RESULT: {hf_id}")
        log(f"  R={R:.3f}, R_ex0={R_ex0:.3f}, hourglass={'YES' if R_ex0 < 0.80 else 'no'}")
        log(f"  σ₁ profile: [{', '.join(f'{s:.2f}' for s in mean_profile)}]")
        log(f"  Time: {elapsed:.0f}s → {out_path}")
        log(f"  ══════════════════════════════════════")

        all_results.append(result)

        del model
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        import shutil
        cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
        if os.path.isdir(cache_dir):
            shutil.rmtree(cache_dir, ignore_errors=True)
            os.makedirs(cache_dir, exist_ok=True)

    # ── Summary ──────────────────────────────────────────────────
    log(f"\n{'='*70}")
    log("A100 BATCH SUMMARY")
    log(f"{'='*70}")

    for r in sorted(all_results, key=lambda x: x["R_ex0"]):
        hg = "YES" if r["hourglass"] else "no"
        log(f"  {r['hf_id']:<45s} R_ex0={r['R_ex0']:.3f}  HG={hg}  layers={r['n_layers']}")

    if failed:
        log(f"\n  Failed: {failed}")

    log("\nDONE.")


if __name__ == "__main__":
    main()
