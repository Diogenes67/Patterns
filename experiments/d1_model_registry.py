"""
D1: Model Registry for Prevalence Sampling Frame
==================================================
29 models across 5 architecture families. Each entry records the covariates
D2's hierarchical model needs: family, scale, objective, topology, training
stage, modality, vocab size.

Usage:
  from d1_model_registry import REGISTRY
  for m in REGISTRY:
      print(m["hf_id"], m["family"], m["params_M"])

Or run standalone to print the full registry as a table.
"""

REGISTRY = [
    # ─── DECODER-ONLY: Pythia (scale ladder, same data/recipe) ───
    {"hf_id": "EleutherAI/pythia-70m",       "family": "decoder", "subfamily": "pythia",  "params_M": 70,    "n_layers": 6,  "d_model": 512,   "objective": "AR", "topology": "standard_residual", "stage": "base", "modality": "text", "vocab_size": 50304},
    {"hf_id": "EleutherAI/pythia-160m",      "family": "decoder", "subfamily": "pythia",  "params_M": 160,   "n_layers": 12, "d_model": 768,   "objective": "AR", "topology": "standard_residual", "stage": "base", "modality": "text", "vocab_size": 50304},
    {"hf_id": "EleutherAI/pythia-410m",      "family": "decoder", "subfamily": "pythia",  "params_M": 410,   "n_layers": 24, "d_model": 1024,  "objective": "AR", "topology": "standard_residual", "stage": "base", "modality": "text", "vocab_size": 50304},
    {"hf_id": "EleutherAI/pythia-1b",        "family": "decoder", "subfamily": "pythia",  "params_M": 1000,  "n_layers": 16, "d_model": 2048,  "objective": "AR", "topology": "standard_residual", "stage": "base", "modality": "text", "vocab_size": 50304},
    {"hf_id": "EleutherAI/pythia-2.8b",      "family": "decoder", "subfamily": "pythia",  "params_M": 2800,  "n_layers": 32, "d_model": 2560,  "objective": "AR", "topology": "standard_residual", "stage": "base", "modality": "text", "vocab_size": 50304},
    {"hf_id": "EleutherAI/pythia-6.9b",      "family": "decoder", "subfamily": "pythia",  "params_M": 6900,  "n_layers": 32, "d_model": 4096,  "objective": "AR", "topology": "standard_residual", "stage": "base", "modality": "text", "vocab_size": 50304},
    {"hf_id": "EleutherAI/pythia-12b",       "family": "decoder", "subfamily": "pythia",  "params_M": 12000, "n_layers": 36, "d_model": 5120,  "objective": "AR", "topology": "standard_residual", "stage": "base", "modality": "text", "vocab_size": 50304},

    # ─── DECODER-ONLY: Llama (base vs instruct) ───
    {"hf_id": "meta-llama/Llama-2-7b-hf",       "family": "decoder", "subfamily": "llama",   "params_M": 7000,  "n_layers": 32, "d_model": 4096, "objective": "AR", "topology": "standard_residual", "stage": "base",    "modality": "text", "vocab_size": 32000},
    {"hf_id": "meta-llama/Llama-2-7b-chat-hf",  "family": "decoder", "subfamily": "llama",   "params_M": 7000,  "n_layers": 32, "d_model": 4096, "objective": "AR", "topology": "standard_residual", "stage": "instruct", "modality": "text", "vocab_size": 32000},

    # ─── DECODER-ONLY: Mistral (base vs instruct) ───
    {"hf_id": "mistralai/Mistral-7B-v0.1",          "family": "decoder", "subfamily": "mistral", "params_M": 7000,  "n_layers": 32, "d_model": 4096, "objective": "AR", "topology": "standard_residual", "stage": "base",    "modality": "text", "vocab_size": 32000},
    {"hf_id": "mistralai/Mistral-7B-Instruct-v0.2", "family": "decoder", "subfamily": "mistral", "params_M": 7000,  "n_layers": 32, "d_model": 4096, "objective": "AR", "topology": "standard_residual", "stage": "instruct", "modality": "text", "vocab_size": 32000},

    # ─── DECODER-ONLY: Falcon ───
    {"hf_id": "tiiuae/falcon-7b", "family": "decoder", "subfamily": "falcon", "params_M": 7000, "n_layers": 32, "d_model": 4544, "objective": "AR", "topology": "standard_residual", "stage": "base", "modality": "text", "vocab_size": 65024},

    # ─── ENCODER-ONLY (MLM — B1 predicts flat/weak hourglass) ───
    {"hf_id": "google-bert/bert-base-uncased",   "family": "encoder", "subfamily": "bert",    "params_M": 110,  "n_layers": 12, "d_model": 768,  "objective": "MLM", "topology": "standard_residual", "stage": "base", "modality": "text", "vocab_size": 30522},
    {"hf_id": "google-bert/bert-large-uncased",  "family": "encoder", "subfamily": "bert",    "params_M": 340,  "n_layers": 24, "d_model": 1024, "objective": "MLM", "topology": "standard_residual", "stage": "base", "modality": "text", "vocab_size": 30522},
    {"hf_id": "FacebookAI/roberta-base",         "family": "encoder", "subfamily": "roberta", "params_M": 125,  "n_layers": 12, "d_model": 768,  "objective": "MLM", "topology": "standard_residual", "stage": "base", "modality": "text", "vocab_size": 50265},
    {"hf_id": "FacebookAI/roberta-large",        "family": "encoder", "subfamily": "roberta", "params_M": 355,  "n_layers": 24, "d_model": 1024, "objective": "MLM", "topology": "standard_residual", "stage": "base", "modality": "text", "vocab_size": 50265},

    # ─── ENCODER-DECODER ───
    {"hf_id": "google-t5/t5-small",  "family": "enc_dec", "subfamily": "t5", "params_M": 60,   "n_layers": 6,  "d_model": 512,  "objective": "span_corruption", "topology": "standard_residual", "stage": "base",    "modality": "text", "vocab_size": 32128},
    {"hf_id": "google-t5/t5-base",   "family": "enc_dec", "subfamily": "t5", "params_M": 220,  "n_layers": 12, "d_model": 768,  "objective": "span_corruption", "topology": "standard_residual", "stage": "base",    "modality": "text", "vocab_size": 32128},
    {"hf_id": "google-t5/t5-large",  "family": "enc_dec", "subfamily": "t5", "params_M": 770,  "n_layers": 24, "d_model": 1024, "objective": "span_corruption", "topology": "standard_residual", "stage": "base",    "modality": "text", "vocab_size": 32128},
    {"hf_id": "google/flan-t5-large", "family": "enc_dec", "subfamily": "t5", "params_M": 770,  "n_layers": 24, "d_model": 1024, "objective": "span_corruption", "topology": "standard_residual", "stage": "instruct", "modality": "text", "vocab_size": 32128},

    # ─── NON-TEXT: Vision ───
    {"hf_id": "google/vit-base-patch16-224",    "family": "vision", "subfamily": "vit",      "params_M": 86,   "n_layers": 12, "d_model": 768,  "objective": "supervised_cls", "topology": "standard_residual", "stage": "base", "modality": "vision", "vocab_size": None},
    {"hf_id": "facebook/dinov2-base",           "family": "vision", "subfamily": "dinov2",   "params_M": 86,   "n_layers": 12, "d_model": 768,  "objective": "self_supervised", "topology": "standard_residual", "stage": "base", "modality": "vision", "vocab_size": None},
    {"hf_id": "facebook/convnext-base-224",     "family": "vision", "subfamily": "convnext", "params_M": 89,   "n_layers": 36, "d_model": None, "objective": "supervised_cls", "topology": "stage_residual",    "stage": "base", "modality": "vision", "vocab_size": None},

    # ─── NON-TEXT: Audio ───
    {"hf_id": "facebook/wav2vec2-base-960h",    "family": "audio", "subfamily": "wav2vec2", "params_M": 95,   "n_layers": 12, "d_model": 768,  "objective": "CTC",             "topology": "standard_residual", "stage": "base", "modality": "audio", "vocab_size": 32},
    {"hf_id": "openai/whisper-small",           "family": "audio", "subfamily": "whisper",  "params_M": 244,  "n_layers": 12, "d_model": 768,  "objective": "AR_conditional",  "topology": "standard_residual", "stage": "base", "modality": "audio", "vocab_size": 51865},
    {"hf_id": "openai/whisper-large-v3",        "family": "audio", "subfamily": "whisper",  "params_M": 1550, "n_layers": 32, "d_model": 1280, "objective": "AR_conditional",  "topology": "standard_residual", "stage": "base", "modality": "audio", "vocab_size": 51866},

    # ─── SSM / RECURRENT (no standard skip connections) ───
    {"hf_id": "state-spaces/mamba-370m-hf",  "family": "ssm", "subfamily": "mamba", "params_M": 370,  "n_layers": 48, "d_model": 1024, "objective": "AR", "topology": "ssm_residual", "stage": "base", "modality": "text", "vocab_size": 50280},
    {"hf_id": "state-spaces/mamba-1.4b-hf",  "family": "ssm", "subfamily": "mamba", "params_M": 1400, "n_layers": 48, "d_model": 2048, "objective": "AR", "topology": "ssm_residual", "stage": "base", "modality": "text", "vocab_size": 50280},
    {"hf_id": "state-spaces/mamba-2.8b-hf",  "family": "ssm", "subfamily": "mamba", "params_M": 2800, "n_layers": 64, "d_model": 2560, "objective": "AR", "topology": "ssm_residual", "stage": "base", "modality": "text", "vocab_size": 50280},
]

# ─── Counts ───
FAMILY_COUNTS = {}
for m in REGISTRY:
    FAMILY_COUNTS[m["family"]] = FAMILY_COUNTS.get(m["family"], 0) + 1


if __name__ == "__main__":
    print(f"D1 Model Registry: {len(REGISTRY)} models")
    print(f"{'─'*90}")
    print(f"{'Family':<10} {'Subfamily':<10} {'HF ID':<45} {'Params':>8} {'Layers':>6} {'Obj':<18} {'Stage':<9}")
    print(f"{'─'*90}")
    for m in REGISTRY:
        params = f"{m['params_M']}M" if m['params_M'] < 1000 else f"{m['params_M']/1000:.1f}B"
        print(f"{m['family']:<10} {m['subfamily']:<10} {m['hf_id']:<45} {params:>8} {m['n_layers']:>6} {m['objective']:<18} {m['stage']:<9}")

    print(f"\n{'─'*40}")
    print("Family breakdown:")
    for fam, count in sorted(FAMILY_COUNTS.items()):
        print(f"  {fam:<12}: {count}")
    print(f"  {'TOTAL':<12}: {len(REGISTRY)}")
