#!/usr/bin/env python3
"""
Phase 1: Hourglass Prevalence Survey
=====================================
Runs the unified per-layer Jacobian measurement across 70+ models
using a single protocol. Resume-safe: skips models already measured.

Usage:
    python run_survey.py                    # full survey, 200 inputs
    python run_survey.py --quick            # quick mode, 20 inputs
    python run_survey.py --group ar_lm      # just autoregressive LMs
    python run_survey.py --model gpt2       # single model

Output: results/survey/ directory with one JSON per model + summary.json
"""

import subprocess
import json
import os
import sys
import time
import argparse
import numpy as np

RESULTS_DIR = "results/survey"

# ═══════════════════════════════════════════════════════════════
# MODEL REGISTRY — 70+ models across 10 architectural families
# ═══════════════════════════════════════════════════════════════

MODELS = {
    # ── Autoregressive Language Models ──
    "ar_lm": [
        # GPT-2 family (4)
        "gpt2",                             # 124M
        "gpt2-medium",                      # 355M
        "gpt2-large",                       # 774M
        "gpt2-xl",                          # 1.5B
        # Pythia family (8)
        "EleutherAI/pythia-70m",
        "EleutherAI/pythia-160m",
        "EleutherAI/pythia-410m",
        "EleutherAI/pythia-1b",
        "EleutherAI/pythia-1.4b",
        "EleutherAI/pythia-2.8b",
        "EleutherAI/pythia-6.9b",
        "EleutherAI/pythia-12b",
        # Llama / Mistral (3)
        "meta-llama/Llama-2-7b-hf",
        "meta-llama/Meta-Llama-3-8B",
        "mistralai/Mistral-7B-v0.1",
        # Qwen (6)
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-3B",
        "Qwen/Qwen2.5-7B",
        "Qwen/Qwen2.5-14B",
        "Qwen/Qwen2.5-32B",
        # Other (3)
        "microsoft/phi-2",
        "google/gemma-2-2b",
        "google/gemma-2-9b",
    ],

    # ── Masked / Encoder-Only ──
    "masked_lm": [
        "google-bert/bert-base-uncased",
        "google-bert/bert-large-uncased",
        "FacebookAI/roberta-base",
        "FacebookAI/roberta-large",
        "google/electra-base-discriminator",
        "google/electra-large-discriminator",
        "microsoft/deberta-v3-base",
    ],

    # ── Encoder-Decoder ──
    "enc_dec": [
        "google-t5/t5-small",
        "google-t5/t5-base",
        "google-t5/t5-large",
        "google-t5/t5-xl",
        "facebook/bart-base",
        "facebook/bart-large",
        "openai/whisper-tiny",
        "openai/whisper-small",
        "openai/whisper-medium",
        "openai/whisper-large-v3",
    ],

    # ── State-Space Models ──
    "ssm": [
        "state-spaces/mamba-130m-hf",
        "state-spaces/mamba-370m-hf",
        "state-spaces/mamba-790m-hf",
        "state-spaces/mamba-1.4b-hf",
        "state-spaces/mamba-2.8b-hf",
    ],

    # ── Hybrids / Other Recurrent ──
    "hybrid": [
        "RWKV/rwkv-4-169m-pile",
        "RWKV/rwkv-4-430m-pile",
        "RWKV/rwkv-4-1b5-pile",
        "google/recurrentgemma-2b",
        "google/recurrentgemma-9b",
    ],

    # ── Vision Transformers ──
    "vision_transformer": [
        "google/vit-base-patch16-224",
        "google/vit-large-patch16-224",
        "facebook/deit-base-distilled-patch16-224",
        "facebook/deit-base-patch16-224",
        "microsoft/swin-tiny-patch4-window7-224",
        "microsoft/swin-base-patch4-window7-224",
    ],

    # ── Vision CNNs ──
    "vision_cnn": [
        "microsoft/resnet-50",
        "microsoft/resnet-101",
        "microsoft/resnet-152",
        "facebook/convnext-base-224",
    ],

    # ── Audio ──
    "audio": [
        "facebook/wav2vec2-base",
        "facebook/wav2vec2-large",
    ],

    # ── Diffusion (U-Net) ──
    # Note: these need special handling — measure_model.py would need
    # a U-Net layer extractor. Include as stretch goal.
    # "diffusion": [
    #     "runwayml/stable-diffusion-v1-5",
    # ],
}


def safe_name(model_id):
    return model_id.replace("/", "__")


def run_model(model_id, quick=False):
    """Run measure_model.py on a single model. Returns (success, result_path)."""
    output_path = os.path.join(RESULTS_DIR, f"{safe_name(model_id)}.json")

    if os.path.exists(output_path):
        print(f"  SKIP (already done): {model_id}")
        return True, output_path

    cmd = [
        sys.executable, "measure_model.py",
        "--model", model_id,
        "--output", output_path,
    ]
    if quick:
        cmd.append("--quick")

    print(f"\n{'─'*60}")
    print(f"  RUNNING: {model_id}")
    print(f"{'─'*60}")

    t0 = time.time()
    try:
        result = subprocess.run(cmd, capture_output=False, text=True, timeout=7200)
        elapsed = time.time() - t0

        if result.returncode == 0 and os.path.exists(output_path):
            print(f"  DONE: {model_id} ({elapsed:.0f}s)")
            return True, output_path
        else:
            print(f"  FAILED: {model_id} (exit code {result.returncode}, {elapsed:.0f}s)")
            return False, None
    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT: {model_id} (>2h)")
        return False, None
    except Exception as e:
        print(f"  ERROR: {model_id}: {e}")
        return False, None


def build_summary():
    """Aggregate all individual results into a summary."""
    summary = {
        "models": [],
        "n_total": 0,
        "n_hourglass": 0,
        "n_failed": 0,
        "by_group": {},
    }

    for group_name, model_list in MODELS.items():
        group_results = []
        for model_id in model_list:
            output_path = os.path.join(RESULTS_DIR, f"{safe_name(model_id)}.json")
            if os.path.exists(output_path):
                with open(output_path) as f:
                    data = json.load(f)

                entry = {
                    "model_id": model_id,
                    "group": group_name,
                    "n_layers": data.get("n_layers"),
                    "n_params": data.get("n_params"),
                    "ratio": data.get("ratio"),
                    "is_hourglass": data.get("is_hourglass"),
                    "sr_range": [
                        min(data["profiles"]["spectral_radius"]["mean_profile"]),
                        max(data["profiles"]["spectral_radius"]["mean_profile"]),
                    ] if "profiles" in data else None,
                    "elapsed_s": data.get("elapsed_s"),
                }
                summary["models"].append(entry)
                group_results.append(entry)
                summary["n_total"] += 1
                if entry["is_hourglass"]:
                    summary["n_hourglass"] += 1
            else:
                summary["n_failed"] += 1

        # Group summary
        if group_results:
            ratios = [r["ratio"] for r in group_results if r["ratio"] is not None]
            n_hg = sum(1 for r in group_results if r["is_hourglass"])
            summary["by_group"][group_name] = {
                "n_models": len(group_results),
                "n_hourglass": n_hg,
                "mean_ratio": float(np.mean(ratios)) if ratios else None,
                "std_ratio": float(np.std(ratios)) if ratios else None,
            }

    summary["prevalence"] = (f"{summary['n_hourglass']}/{summary['n_total']}"
                             if summary["n_total"] > 0 else "0/0")

    summary_path = os.path.join(RESULTS_DIR, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def print_summary(summary):
    """Print a formatted summary table."""
    print(f"\n{'='*80}")
    print("HOURGLASS PREVALENCE SURVEY — SUMMARY")
    print(f"{'='*80}")
    print(f"\nPrevalence: {summary['prevalence']} models show hourglass (R < 0.80)")
    print(f"Failed/skipped: {summary['n_failed']}")

    print(f"\n{'Group':<25} {'N':>4} {'HG':>4} {'%':>6} {'Mean R':>8} {'Std R':>8}")
    print("─" * 60)
    for group_name, gs in summary["by_group"].items():
        pct = 100 * gs["n_hourglass"] / gs["n_models"] if gs["n_models"] > 0 else 0
        mr = f"{gs['mean_ratio']:.4f}" if gs["mean_ratio"] is not None else "—"
        sr = f"{gs['std_ratio']:.4f}" if gs["std_ratio"] is not None else "—"
        print(f"{group_name:<25} {gs['n_models']:>4} {gs['n_hourglass']:>4} "
              f"{pct:>5.1f}% {mr:>8} {sr:>8}")

    print(f"\n{'Model':<45} {'Layers':>6} {'Params':>10} {'Ratio':>8} {'HG':>4}")
    print("─" * 78)
    for m in sorted(summary["models"], key=lambda x: x.get("ratio", 999)):
        params_str = f"{m['n_params']/1e6:.0f}M" if m["n_params"] else "?"
        hg_str = "YES" if m["is_hourglass"] else "no"
        print(f"{m['model_id']:<45} {m['n_layers'] or 0:>6} {params_str:>10} "
              f"{m['ratio']:>8.4f} {hg_str:>4}")


def main():
    parser = argparse.ArgumentParser(description="Run hourglass prevalence survey")
    parser.add_argument("--quick", action="store_true", help="Quick mode (fewer inputs)")
    parser.add_argument("--group", default=None,
                        help=f"Run only one group: {list(MODELS.keys())}")
    parser.add_argument("--model", default=None, help="Run a single model by ID")
    parser.add_argument("--summary-only", action="store_true",
                        help="Just rebuild the summary from existing results")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    if args.summary_only:
        summary = build_summary()
        print_summary(summary)
        return

    if args.model:
        success, path = run_model(args.model, quick=args.quick)
        if success:
            summary = build_summary()
            print_summary(summary)
        return

    # Run selected groups
    groups = [args.group] if args.group else list(MODELS.keys())
    total_models = sum(len(MODELS[g]) for g in groups if g in MODELS)

    print(f"{'='*60}")
    print(f"HOURGLASS PREVALENCE SURVEY")
    print(f"{'='*60}")
    print(f"Groups: {groups}")
    print(f"Total models: {total_models}")
    print(f"Mode: {'quick' if args.quick else 'full'}")
    print(f"Output: {RESULTS_DIR}/")

    t0 = time.time()
    successes = 0
    failures = 0

    for group in groups:
        if group not in MODELS:
            print(f"Unknown group: {group}")
            continue

        print(f"\n{'='*60}")
        print(f"GROUP: {group} ({len(MODELS[group])} models)")
        print(f"{'='*60}")

        for model_id in MODELS[group]:
            success, path = run_model(model_id, quick=args.quick)
            if success:
                successes += 1
            else:
                failures += 1

    elapsed = time.time() - t0
    print(f"\n\nSurvey complete: {successes} succeeded, {failures} failed, {elapsed:.0f}s total")

    summary = build_summary()
    print_summary(summary)


if __name__ == "__main__":
    main()
