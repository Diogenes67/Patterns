#!/usr/bin/env python3
"""
E15: Mechanistic decomposition on natural inputs
=================================================

Addresses the methodological gap: the survey uses natural-image R_ex0 values
(E14, CIFAR-100) but the mechanistic decomposition (branch, cross-token,
sublayer) was run on random-pixel inputs. This script repeats all three
analyses on the same CIFAR-100 images used for the survey, plus re-profiles
Whisper-small on natural audio (LibriSpeech).

Part A — Vision (ViT-base + DINOv2-base):
  1. Full-layer σ₁ profile (survey replication)
  2. Sublayer decomposition (attention vs MLP branch σ₁)
  3. Branch decomposition + α-sweep
  4. Cross-token decomposition (self-token vs cross-token σ₁)

Part B — Audio (Whisper-small):
  1. Full-layer σ₁ profile on natural speech (LibriSpeech clean)

Uses CIFAR-100 test set for vision (same as E14 survey), LibriSpeech
test-clean for Whisper. Falls back to random inputs only as last resort.

Designed for Colab T4/A100. Estimated runtime: 60-90 min on T4.
"""

import subprocess, sys
print("Installing deps...", flush=True)
for pkg in ["transformers>=4.44.0", "datasets", "Pillow", "torchvision",
            "soundfile", "librosa"]:
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("Deps done.", flush=True)

import torch
import numpy as np
import json, os, time, gc
from collections import defaultdict

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32
SEED = 42

# ── Profiling params ────────────────────────────────────────────
N_INPUTS = 5          # images/audio clips per model
N_TOKENS = 16         # sampled patch positions per input
N_PROBES = 4          # random starts for power iteration (sublayer)
N_ITERS = 50          # power iteration steps
PI_RESTARTS_BRANCH = 3
PI_ITERS_BRANCH = 30
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
K_CROSS = 8           # source positions for cross-token

try:
    _base = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _base = os.getcwd()

RESULTS_DIR = os.path.join(_base, "results", "e15_natural_mechanistic")
os.makedirs(RESULTS_DIR, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)

def log(msg): print(msg, flush=True)

log(f"Device: {DEVICE}")
if DEVICE == "cuda":
    log(f"GPU: {torch.cuda.get_device_name()}")
    log(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB"
        if hasattr(torch.cuda.get_device_properties(0), 'total_mem')
        else f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


# ═══════════════════════════════════════════════════════════════
# INFRASTRUCTURE
# ═══════════════════════════════════════════════════════════════

def compute_R_ex0(profile):
    p = np.array(profile[1:])
    n = len(p)
    if n < 3: return float('inf')
    t1, t2 = n // 3, 2 * n // 3
    mid = np.mean(p[t1:t2])
    edge = np.mean(np.concatenate([p[:t1], p[t2:]]))
    return float(mid / edge) if edge > 0 else float('inf')

def compute_uptick(profile):
    p = np.array(profile[1:])
    n = len(p)
    if n < 3: return 1.0
    t1, t2 = n // 3, 2 * n // 3
    mid = np.mean(p[t1:t2])
    late = np.mean(p[t2:])
    return float(late / mid) if mid > 0 else 1.0

def estimate_sigma1(f, x_t, d, n_probes=N_PROBES, n_iters=N_ITERS):
    """Power iteration on J^T J via JVP+VJP."""
    best_sigma = 0.0
    for probe_idx in range(n_probes):
        torch.manual_seed(SEED + probe_idx * 1000 + hash(str(x_t.sum().item())) % 10000)
        v = torch.randn(d, device=x_t.device, dtype=DTYPE)
        v = v / (v.norm() + 1e-12)
        sigma = 0.0
        for it in range(n_iters):
            _, w = torch.func.jvp(f, (x_t.detach(),), (v,))
            w = w.detach()
            _, vjp_fn = torch.func.vjp(f, x_t.detach())
            u = vjp_fn(w)[0].detach().float()
            sigma = np.sqrt(max(u.norm().item(), 0))
            if u.norm().item() > 1e-20:
                v = u / (u.norm() + 1e-12)
            else:
                break
        best_sigma = max(best_sigma, sigma)
    return best_sigma


# ═══════════════════════════════════════════════════════════════
# INPUT DATA
# ═══════════════════════════════════════════════════════════════

def load_cifar100_images(n=N_INPUTS):
    """Load CIFAR-100 test images — same source as E14 survey."""
    from PIL import Image
    from datasets import load_dataset
    log("  Loading CIFAR-100 test images (matching E14 survey)...")
    ds = load_dataset("cifar100", split="test")
    rng = np.random.RandomState(SEED)
    indices = rng.choice(len(ds), size=n, replace=False)
    images = []
    for idx in indices:
        img = ds[int(idx)]["img"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = img.resize((224, 224), Image.BILINEAR)
        images.append(img)
    log(f"  Loaded {len(images)} CIFAR-100 test images (224×224)")
    return images

def load_natural_audio(n=N_INPUTS):
    """Load natural speech from LibriSpeech test-clean.
    Falls back to Common Voice, then random audio.
    """
    log("  Loading natural audio (LibriSpeech test-clean)...")
    try:
        from datasets import load_dataset
        ds = load_dataset("librispeech_asr", "clean", split="test",
                          streaming=True, trust_remote_code=True)
        clips = []
        for i, sample in enumerate(ds):
            if i >= n:
                break
            audio = np.array(sample["audio"]["array"], dtype=np.float32)
            sr = sample["audio"]["sampling_rate"]
            # Whisper expects 16kHz, pad/truncate to 30 seconds
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            # Pad to 30 seconds or truncate
            target_len = 16000 * 30
            if len(audio) < target_len:
                audio = np.pad(audio, (0, target_len - len(audio)))
            else:
                audio = audio[:target_len]
            clips.append(audio)
        if len(clips) >= n:
            log(f"  Loaded {len(clips)} LibriSpeech test-clean clips (30s, 16kHz)")
            return clips, "librispeech_clean_test"
    except Exception as e:
        log(f"  LibriSpeech failed: {e}")

    # Fallback: random audio (label clearly)
    log("  Falling back to random audio...")
    rng = np.random.RandomState(SEED)
    clips = []
    for i in range(n):
        audio = rng.randn(16000 * 30).astype(np.float32) * 0.1
        clips.append(audio)
    log(f"  Using {len(clips)} random audio clips (fallback)")
    return clips, "random_audio"


# ═══════════════════════════════════════════════════════════════
# VISION: FUNCTION FACTORIES
# ═══════════════════════════════════════════════════════════════

def make_attn_fn(layer, clean_hidden, token_pos, arch):
    if arch == "vit":
        ln = layer.layernorm_before
    else:
        ln = layer.norm1
    attn = layer.attention
    def f(x_t):
        h = clean_hidden.clone()
        h[0, token_pos, :] = x_t
        normed = ln(h)
        out = attn(normed)
        if isinstance(out, tuple):
            out = out[0]
        return out[0, token_pos, :] if out.dim() == 3 else out[token_pos, :]
    return f

def make_mlp_fn(layer, clean_post_attn, token_pos, arch):
    if arch == "vit":
        ln = layer.layernorm_after
    else:
        ln = layer.norm2
    def f(x_t):
        h = clean_post_attn.clone()
        h[0, token_pos, :] = x_t
        normed = ln(h)
        if arch == "vit":
            inter = layer.intermediate(normed)
            mlp_out = layer.output.dense(inter)
            mlp_out = layer.output.dropout(mlp_out)
        else:
            mlp_out = layer.mlp(normed)
        return mlp_out[0, token_pos, :] if mlp_out.dim() == 3 else mlp_out[token_pos, :]
    return f

def make_full_fn(layer, clean_hidden, token_pos):
    def f(x_t):
        h = clean_hidden.clone()
        h[0, token_pos, :] = x_t
        out = layer(h)
        if isinstance(out, tuple):
            out = out[0]
        return out[0, token_pos, :] if out.dim() == 3 else out[token_pos, :]
    return f

def make_branch_fn(layer, clean_hidden, token_pos):
    def f(x_t):
        h = clean_hidden.clone()
        h[0, token_pos, :] = x_t
        out = layer(h)
        if isinstance(out, tuple):
            out = out[0]
        out_t = out[0, token_pos, :] if out.dim() == 3 else out[token_pos, :]
        return out_t - x_t
    return f

def make_alpha_fn(layer, clean_hidden, token_pos, alpha):
    def f(x_t):
        h = clean_hidden.clone()
        h[0, token_pos, :] = x_t
        out = layer(h)
        if isinstance(out, tuple):
            out = out[0]
        out_t = out[0, token_pos, :] if out.dim() == 3 else out[token_pos, :]
        branch = out_t - x_t
        return x_t + alpha * branch
    return f

def make_self_fn(layer, clean_hidden, token_pos):
    def f(x_t):
        h = clean_hidden.clone()
        h[0, token_pos, :] = x_t
        out = layer(h)
        if isinstance(out, tuple):
            out = out[0]
        return out[0, token_pos, :]
    return f

def make_cross_fn(layer, clean_hidden, source_pos, target_pos):
    def f(x_s):
        h = clean_hidden.clone()
        h[0, source_pos, :] = x_s
        out = layer(h)
        if isinstance(out, tuple):
            out = out[0]
        return out[0, target_pos, :]
    return f


# ═══════════════════════════════════════════════════════════════
# ACTIVATION CAPTURE
# ═══════════════════════════════════════════════════════════════

def capture_layer_activations(model, layer, pixel_values, arch):
    captured = {"hidden": None, "post_attn": None}
    hooks = []
    def pre_hook(m, args):
        captured["hidden"] = args[0].detach().clone().float()
    hooks.append(layer.register_forward_pre_hook(pre_hook))
    ln2 = layer.layernorm_after if arch == "vit" else layer.norm2
    def post_attn_hook(m, args):
        captured["post_attn"] = args[0].detach().clone().float()
    hooks.append(ln2.register_forward_pre_hook(post_attn_hook))
    with torch.no_grad():
        model(pixel_values)
    for h in hooks:
        h.remove()
    return captured

def capture_layer_input(model, layer, pixel_values):
    captured = {"hidden": None}
    def pre_hook(m, args):
        captured["hidden"] = args[0].detach().clone().float()
    h = layer.register_forward_pre_hook(pre_hook)
    with torch.no_grad():
        model(pixel_values)
    h.remove()
    return captured


# ═══════════════════════════════════════════════════════════════
# PART A: VISION MECHANISTIC DECOMPOSITION
# ═══════════════════════════════════════════════════════════════

VISION_MODELS = [
    {"key": "vit-base", "hf_id": "google/vit-base-patch16-224",
     "arch": "vit", "patch_size": 16,
     "R_ex0_natural": 0.802, "R_ex0_random": 0.703},
    {"key": "dinov2-base", "hf_id": "facebook/dinov2-base",
     "arch": "dinov2", "patch_size": 14,
     "R_ex0_natural": 0.764, "R_ex0_random": 1.036},
]

def run_vision_model(cfg, images):
    from transformers import AutoModel, AutoImageProcessor

    key = cfg["key"]
    hf_id = cfg["hf_id"]
    arch = cfg["arch"]
    patch_size = cfg["patch_size"]

    out_path = os.path.join(RESULTS_DIR, f"{key}_natural.json")
    if os.path.exists(out_path):
        log(f"\nSkip {key} (already completed)")
        return json.load(open(out_path))

    log(f"\n{'='*60}")
    log(f"  MODEL: {key} (R_ex0_natural={cfg['R_ex0_natural']}, "
        f"R_ex0_random={cfg['R_ex0_random']})")
    log(f"{'='*60}")

    t0_total = time.time()

    log(f"  Loading {hf_id}...")
    model = AutoModel.from_pretrained(hf_id, dtype=DTYPE,
                                       attn_implementation="eager").to(DEVICE)
    model.eval()
    processor = AutoImageProcessor.from_pretrained(hf_id)

    layers = list(model.encoder.layer)
    d_model = model.config.hidden_size
    n_layers = len(layers)
    n_patches = (224 // patch_size) ** 2
    log(f"  Loaded: {n_layers} layers, d={d_model}, "
        f"patch_size={patch_size}, n_patches={n_patches}")

    # ── 1. Full-layer σ₁ profile ──
    log(f"\n  ── Full-layer profile ──")
    full_profile_vals = defaultdict(list)
    for inp_idx in range(N_INPUTS):
        img = images[inp_idx]
        pv = processor(images=img, return_tensors="pt")["pixel_values"].to(DEVICE).to(DTYPE)
        np.random.seed(SEED + inp_idx)
        tok_positions = sorted(np.random.choice(
            range(1, n_patches + 1), size=min(N_TOKENS, n_patches), replace=False))
        for li in range(n_layers):
            cap = capture_layer_input(model, layers[li], pv)
            clean_h = cap["hidden"]
            for tok_idx in tok_positions:
                f = make_full_fn(layers[li], clean_h, tok_idx)
                x_t = clean_h[0, tok_idx, :].detach()
                s1 = estimate_sigma1(f, x_t, d_model)
                full_profile_vals[li].append(s1)
        log(f"    Input {inp_idx+1}/{N_INPUTS} done")

    full_profile = [float(np.mean(full_profile_vals[li])) for li in range(n_layers)]
    full_R = compute_R_ex0(full_profile)
    log(f"  Full-layer R_ex0 = {full_R:.4f} "
        f"(survey natural: {cfg['R_ex0_natural']}, random: {cfg['R_ex0_random']})")

    # ── 2. Sublayer decomposition ──
    log(f"\n  ── Sublayer decomposition ──")
    attn_vals = defaultdict(list)
    mlp_vals = defaultdict(list)
    for inp_idx in range(N_INPUTS):
        img = images[inp_idx]
        pv = processor(images=img, return_tensors="pt")["pixel_values"].to(DEVICE).to(DTYPE)
        np.random.seed(SEED + inp_idx)
        tok_positions = sorted(np.random.choice(
            range(1, n_patches + 1), size=min(N_TOKENS, n_patches), replace=False))
        for li in range(n_layers):
            cap = capture_layer_activations(model, layers[li], pv, arch)
            clean_h = cap["hidden"]
            clean_post_attn = cap["post_attn"]
            for tok_idx in tok_positions:
                x_t = clean_h[0, tok_idx, :].detach()
                f_attn = make_attn_fn(layers[li], clean_h, tok_idx, arch)
                attn_vals[li].append(estimate_sigma1(f_attn, x_t, d_model))
                x_t_mlp = clean_post_attn[0, tok_idx, :].detach()
                f_mlp = make_mlp_fn(layers[li], clean_post_attn, tok_idx, arch)
                mlp_vals[li].append(estimate_sigma1(f_mlp, x_t_mlp, d_model))
        log(f"    Input {inp_idx+1}/{N_INPUTS} done")

    attn_profile = [float(np.mean(attn_vals[li])) for li in range(n_layers)]
    mlp_profile = [float(np.mean(mlp_vals[li])) for li in range(n_layers)]
    log(f"  Attn R_ex0 = {compute_R_ex0(attn_profile):.4f}")
    log(f"  MLP R_ex0 = {compute_R_ex0(mlp_profile):.4f}")

    # ── 3. Branch decomposition + α-sweep ──
    log(f"\n  ── Branch decomposition + α-sweep ──")
    branch_vals = defaultdict(list)
    alpha_vals = {a: defaultdict(list) for a in ALPHAS}
    for inp_idx in range(N_INPUTS):
        img = images[inp_idx]
        pv = processor(images=img, return_tensors="pt")["pixel_values"].to(DEVICE).to(DTYPE)
        np.random.seed(SEED + inp_idx)
        tok_positions = sorted(np.random.choice(
            range(1, n_patches + 1), size=min(N_TOKENS, n_patches), replace=False))
        for li in range(n_layers):
            cap = capture_layer_input(model, layers[li], pv)
            clean_h = cap["hidden"]
            for tok_idx in tok_positions:
                x_t = clean_h[0, tok_idx, :].detach()
                f_branch = make_branch_fn(layers[li], clean_h, tok_idx)
                s1_b = estimate_sigma1(f_branch, x_t, d_model,
                                       n_probes=PI_RESTARTS_BRANCH,
                                       n_iters=PI_ITERS_BRANCH)
                branch_vals[li].append(s1_b)
                for alpha in ALPHAS:
                    f_a = make_alpha_fn(layers[li], clean_h, tok_idx, alpha)
                    s1_a = estimate_sigma1(f_a, x_t, d_model,
                                           n_probes=PI_RESTARTS_BRANCH,
                                           n_iters=PI_ITERS_BRANCH)
                    alpha_vals[alpha][li].append(s1_a)
        log(f"    Input {inp_idx+1}/{N_INPUTS} done")

    branch_profile = [float(np.mean(branch_vals[li])) for li in range(n_layers)]
    branch_R = compute_R_ex0(branch_profile)
    log(f"  Branch R_ex0 = {branch_R:.4f}")
    log(f"  α-sweep R_ex0:")
    alpha_results = {}
    for alpha in ALPHAS:
        prof = [float(np.mean(alpha_vals[alpha][li])) for li in range(n_layers)]
        r = compute_R_ex0(prof)
        alpha_results[str(alpha)] = {"profile": [round(v, 4) for v in prof],
                                      "R_ex0": round(r, 4)}
        log(f"    α={alpha:.2f}: R_ex0={r:.4f}")

    # ── 4. Cross-token decomposition ──
    log(f"\n  ── Cross-token decomposition ──")
    target_pos = n_patches // 2 + 1
    source_positions = []
    step = n_patches // (K_CROSS + 2)
    for i in range(1, K_CROSS + 1):
        pos = i * step + 1
        if pos != target_pos:
            source_positions.append(pos)
    source_positions = source_positions[:K_CROSS]
    log(f"  Target pos: {target_pos}, Sources: {source_positions}")

    self_vals = defaultdict(list)
    cross_vals = defaultdict(list)
    for inp_idx in range(N_INPUTS):
        img = images[inp_idx]
        pv = processor(images=img, return_tensors="pt")["pixel_values"].to(DEVICE).to(DTYPE)
        for li in range(n_layers):
            cap = capture_layer_input(model, layers[li], pv)
            clean_h = cap["hidden"]
            actual_seq = clean_h.shape[1]
            x_t = clean_h[0, target_pos, :].detach()
            f_self = make_self_fn(layers[li], clean_h, target_pos)
            self_vals[li].append(estimate_sigma1(f_self, x_t, d_model))
            cross_layer = []
            for src in source_positions:
                if src >= actual_seq:
                    continue
                x_s = clean_h[0, src, :].detach()
                f_cross = make_cross_fn(layers[li], clean_h, src, target_pos)
                cross_layer.append(estimate_sigma1(f_cross, x_s, d_model))
            cross_vals[li].append(float(np.mean(cross_layer)) if cross_layer else 0.0)
        log(f"    Input {inp_idx+1}/{N_INPUTS} done")

    self_profile = [float(np.mean(self_vals[li])) for li in range(n_layers)]
    cross_profile = [float(np.mean(cross_vals[li])) for li in range(n_layers)]
    ratio_profile = [c / (s + 1e-10) for s, c in zip(self_profile, cross_profile)]
    log(f"  Self-token R_ex0 = {compute_R_ex0(self_profile):.4f}")
    log(f"  Cross-token R_ex0 = {compute_R_ex0(cross_profile):.4f}")

    # ── Summary table ──
    log(f"\n  {'Layer':>5} {'Full':>8} {'Attn':>8} {'MLP':>8} "
        f"{'Branch':>8} {'Self':>8} {'Cross':>8} {'Ratio':>8}")
    log(f"  {'─'*65}")
    for li in range(n_layers):
        log(f"  {li:>5} {full_profile[li]:>8.3f} {attn_profile[li]:>8.3f} "
            f"{mlp_profile[li]:>8.3f} {branch_profile[li]:>8.3f} "
            f"{self_profile[li]:>8.3f} {cross_profile[li]:>8.3f} "
            f"{ratio_profile[li]:>8.4f}")

    # ── Save results ──
    result = {
        "model": key,
        "hf_id": hf_id,
        "arch": arch,
        "input_type": "cifar100_test_224",
        "n_inputs": N_INPUTS,
        "n_tokens_per_input": N_TOKENS,
        "patch_size": patch_size,
        "n_patches": n_patches,
        "n_layers": n_layers,
        "d_model": d_model,
        "R_ex0_natural_survey": cfg["R_ex0_natural"],
        "R_ex0_random_survey": cfg["R_ex0_random"],
        "full_layer": {
            "profile": [round(v, 4) for v in full_profile],
            "R_ex0": round(full_R, 4),
        },
        "sublayer": {
            "attn_profile": [round(v, 4) for v in attn_profile],
            "mlp_profile": [round(v, 4) for v in mlp_profile],
            "attn_R_ex0": round(compute_R_ex0(attn_profile), 4),
            "mlp_R_ex0": round(compute_R_ex0(mlp_profile), 4),
        },
        "branch": {
            "profile": [round(v, 4) for v in branch_profile],
            "R_ex0": round(branch_R, 4),
            "uptick": round(compute_uptick(branch_profile), 4),
            "alpha_sweep": alpha_results,
        },
        "cross_token": {
            "self_profile": [round(v, 4) for v in self_profile],
            "cross_profile": [round(v, 4) for v in cross_profile],
            "ratio_profile": [round(v, 4) for v in ratio_profile],
            "R_ex0_self": round(compute_R_ex0(self_profile), 4),
            "R_ex0_cross": round(compute_R_ex0(cross_profile), 4),
        },
        "elapsed_minutes": round((time.time() - t0_total) / 60, 1),
    }

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    log(f"\n  Saved: {out_path}")
    log(f"  Total elapsed: {result['elapsed_minutes']:.1f} min")

    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return result


# ═══════════════════════════════════════════════════════════════
# PART B: WHISPER ON NATURAL AUDIO
# ═══════════════════════════════════════════════════════════════

def run_whisper(audio_clips, audio_source):
    from transformers import AutoModel, AutoProcessor

    out_path = os.path.join(RESULTS_DIR, "whisper-small_natural.json")
    if os.path.exists(out_path):
        log(f"\nSkip Whisper (already completed)")
        return json.load(open(out_path))

    hf_id = "openai/whisper-small"
    log(f"\n{'='*60}")
    log(f"  MODEL: Whisper-small (audio encoder)")
    log(f"  Audio source: {audio_source}")
    log(f"{'='*60}")

    t0 = time.time()

    model = AutoModel.from_pretrained(hf_id, dtype=DTYPE,
                                       attn_implementation="eager").to(DEVICE).eval()
    proc = AutoProcessor.from_pretrained(hf_id)
    encoder = model.encoder
    layers = list(encoder.layers)
    n_layers = len(layers)
    d_model = model.config.d_model
    log(f"  Loaded: {n_layers} encoder layers, d={d_model}")

    # Prepare mel spectrograms
    inputs = []
    for clip in audio_clips:
        feats = proc(clip, sampling_rate=16000, return_tensors="pt")
        inputs.append(feats.input_features[0])
    log(f"  {len(inputs)} audio inputs prepared")

    # Hook-based profiling (same protocol as census)
    from collections import defaultdict
    sigma1_vals = defaultdict(list)

    for inp_idx, inp in enumerate(inputs):
        mel = inp.unsqueeze(0).to(DEVICE).to(DTYPE)

        for li in range(n_layers):
            layer = layers[li]
            captured = {"hidden": None}
            def pre_hook(m, args):
                captured["hidden"] = args[0].detach().clone().float()
            h = layer.register_forward_pre_hook(pre_hook)
            with torch.no_grad():
                encoder(mel)
            h.remove()

            clean_h = captured["hidden"]
            seq_len = clean_h.shape[1]
            # Sample token positions
            np.random.seed(SEED + inp_idx * 100 + li)
            tok_positions = sorted(np.random.choice(
                seq_len, size=min(16, seq_len), replace=False))

            for tok_idx in tok_positions:
                x_t = clean_h[0, tok_idx, :].detach()
                def make_full(layer_ref, ch, tp):
                    def f(x):
                        hh = ch.clone()
                        hh[0, tp, :] = x
                        out = layer_ref(hh, attention_mask=None)
                        if isinstance(out, tuple):
                            out = out[0]
                        return out[0, tp, :]
                    return f
                f = make_full(layer, clean_h, tok_idx)
                s1 = estimate_sigma1(f, x_t, d_model, n_probes=4, n_iters=50)
                sigma1_vals[li].append(s1)

        log(f"    Input {inp_idx+1}/{len(inputs)} done")

    profile = [float(np.mean(sigma1_vals[li])) for li in range(n_layers)]
    R_ex0 = compute_R_ex0(profile)

    log(f"\n  Whisper σ₁ profile (natural audio):")
    for li in range(n_layers):
        log(f"    L{li:2d}: {profile[li]:.4f}")
    log(f"  R_ex0 = {R_ex0:.4f} (census random: 0.742)")

    result = {
        "model": "whisper-small",
        "hf_id": hf_id,
        "audio_source": audio_source,
        "n_inputs": len(audio_clips),
        "n_layers": n_layers,
        "d_model": d_model,
        "profile": [round(v, 4) for v in profile],
        "R_ex0": round(R_ex0, 4),
        "R_ex0_census_random": 0.742,
        "elapsed_minutes": round((time.time() - t0) / 60, 1),
    }

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    log(f"  Saved: {out_path}")

    del model
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return result


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    whisper_only = WHISPER_ONLY

    log("E15: Mechanistic decomposition on natural inputs")
    log("=" * 60)
    if whisper_only:
        log("MODE: Whisper-only (skipping vision models)\n")
    else:
        log(f"Input protocol: CIFAR-100 test (vision), LibriSpeech clean (audio)")
        log(f"This addresses the survey/decomposition input mismatch.\n")

    vision_results = {}
    if not whisper_only:
        # Load images once for both vision models
        images = load_cifar100_images(N_INPUTS)

        # Part A: Vision mechanistic decomposition
        for cfg in VISION_MODELS:
            result = run_vision_model(cfg, images)
            vision_results[cfg["key"]] = result

    # Part B: Whisper on natural audio
    audio_clips, audio_source = load_natural_audio(N_INPUTS)
    whisper_result = run_whisper(audio_clips, audio_source)

    # ── Summary ──
    log(f"\n{'='*60}")
    log(f"  E15 SUMMARY")
    log(f"{'='*60}")

    for key, r in vision_results.items():
        log(f"\n  {key}:")
        log(f"    Full-layer R_ex0 (natural): {r['full_layer']['R_ex0']:.4f} "
            f"(survey: {r['R_ex0_natural_survey']})")
        log(f"    Sublayer: attn R={r['sublayer']['attn_R_ex0']:.4f}, "
            f"mlp R={r['sublayer']['mlp_R_ex0']:.4f}")
        log(f"    Branch R_ex0: {r['branch']['R_ex0']:.4f}")
        log(f"    Cross-token: self R={r['cross_token']['R_ex0_self']:.4f}, "
            f"cross R={r['cross_token']['R_ex0_cross']:.4f}")

    log(f"\n  Whisper-small:")
    log(f"    R_ex0 (natural audio): {whisper_result['R_ex0']:.4f} "
        f"(census random: {whisper_result['R_ex0_census_random']})")
    log(f"    Audio source: {whisper_result['audio_source']}")

    # Save combined summary
    summary = {
        "experiment": "E15: Mechanistic decomposition on natural inputs",
        "purpose": "Close survey/decomposition input mismatch",
        "vision_input": "cifar100_test_224",
        "audio_input": audio_source,
        "vision": {},
        "whisper": {
            "R_ex0_natural": whisper_result["R_ex0"],
            "R_ex0_random": 0.742,
            "classification_changed": (whisper_result["R_ex0"] >= 0.80) != (0.742 >= 0.80),
        }
    }
    for key, r in vision_results.items():
        summary["vision"][key] = {
            "full_R_ex0_natural": r["full_layer"]["R_ex0"],
            "full_R_ex0_survey": r["R_ex0_natural_survey"],
            "branch_R_ex0": r["branch"]["R_ex0"],
            "attn_R_ex0": r["sublayer"]["attn_R_ex0"],
            "mlp_R_ex0": r["sublayer"]["mlp_R_ex0"],
            "self_token_R_ex0": r["cross_token"]["R_ex0_self"],
            "cross_token_R_ex0": r["cross_token"]["R_ex0_cross"],
        }

    with open(os.path.join(RESULTS_DIR, "e15_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log(f"\n  Summary saved to {RESULTS_DIR}/e15_summary.json")
    log(f"\nE15 complete.")


WHISPER_ONLY = True  # Set False to run full (vision + audio)

if __name__ == "__main__":
    main()
