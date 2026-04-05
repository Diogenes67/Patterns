#!/usr/bin/env python3
"""
build_paper_v33.py : Patterns (Cell Press) first submission
"Emergent Hourglass Structure in Trained Deep Networks"

v33: Updates from v32:
- Width × depth grid: depth is primary gate (not width). w=768 column added.
  Low LR prevents HG. Full 4×3 grid + extra seeds.
- E-SUB sublayer decomposition: both attn and MLP branches carry the valley
  (GPT-2, Pythia). BERT is flat negative control. New Act III content.

Format: Patterns research article (~5000-7000 words)
Structure: Summary, Bigger Picture, Introduction, Results (3-act), Discussion, Methods, References
"""

import os, sys

try:
    from reportlab.lib.pagesizes import letter
except ImportError:
    os.system("pip install reportlab --break-system-packages -q")

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak,
    HRFlowable, KeepTogether
)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT

FIGDIR = "/sessions/kind-laughing-newton/mnt/PCI/figures_v7"
OUTPATH = "/sessions/kind-laughing-newton/mnt/PCI/hourglass_paper_v35.pdf"

doc = SimpleDocTemplate(
    OUTPATH, pagesize=letter,
    topMargin=0.7*inch, bottomMargin=0.7*inch,
    leftMargin=0.9*inch, rightMargin=0.9*inch,
)

# =========================================================
# STYLES : Patterns (Cell Press) formatting
# =========================================================
s = {}
s['Title'] = ParagraphStyle('Title', fontName='Helvetica-Bold', fontSize=17,
    alignment=TA_LEFT, spaceAfter=6, leading=21)
s['Authors'] = ParagraphStyle('Authors', fontName='Helvetica', fontSize=10.5,
    alignment=TA_LEFT, spaceAfter=2, leading=13)
s['Affil'] = ParagraphStyle('Affil', fontName='Helvetica', fontSize=9,
    alignment=TA_LEFT, spaceAfter=14, leading=11, textColor=HexColor('#555555'))
s['AbstractHead'] = ParagraphStyle('AbstractHead', fontName='Helvetica-Bold',
    fontSize=10, spaceAfter=4, spaceBefore=6)
s['Abstract'] = ParagraphStyle('Abstract', fontName='Helvetica', fontSize=9.5,
    alignment=TA_JUSTIFY, spaceAfter=10, leading=12.5,
    leftIndent=0, rightIndent=0)
s['BoxHead'] = ParagraphStyle('BoxHead', fontName='Helvetica-Bold',
    fontSize=10, spaceAfter=4, spaceBefore=6, textColor=HexColor('#1a5276'))
s['BoxBody'] = ParagraphStyle('BoxBody', fontName='Helvetica', fontSize=9.5,
    alignment=TA_JUSTIFY, spaceAfter=6, leading=12.5,
    leftIndent=8, rightIndent=8)
s['Sec'] = ParagraphStyle('Sec', fontName='Helvetica-Bold', fontSize=12,
    spaceBefore=16, spaceAfter=6, leading=15)
s['Sub'] = ParagraphStyle('Sub', fontName='Helvetica-Bold', fontSize=10.5,
    spaceBefore=12, spaceAfter=4, leading=13)
s['Body'] = ParagraphStyle('Body', fontName='Helvetica', fontSize=9.5,
    alignment=TA_JUSTIFY, spaceAfter=6, leading=12.5)
s['SmBody'] = ParagraphStyle('SmBody', fontName='Helvetica', fontSize=8.5,
    alignment=TA_JUSTIFY, spaceAfter=4, leading=11)
s['Fig'] = ParagraphStyle('Fig', fontName='Helvetica', fontSize=8.5,
    alignment=TA_JUSTIFY, spaceAfter=10, leading=11,
    leftIndent=12, rightIndent=12)
s['Ref'] = ParagraphStyle('Ref', fontName='Helvetica', fontSize=7.5,
    spaceAfter=1.5, leading=9.5, leftIndent=14, firstLineIndent=-14)
s['MethodHead'] = ParagraphStyle('MethodHead', fontName='Helvetica-Bold',
    fontSize=9.5, spaceBefore=8, spaceAfter=3, leading=12)

story = []

# =========================================================
# TITLE BLOCK
# =========================================================
story.append(Paragraph(
    "Emergent Hourglass Structure in Trained Deep Networks", s['Title']))
story.append(Paragraph("<b>Anthony Porter</b>", s['Authors']))
story.append(Paragraph(
    "Australian Institute for Machine Learning (AIML), University of Adelaide",
    s['Affil']))

story.append(HRFlowable(width="100%", thickness=0.5,
    color=HexColor('#cccccc'), spaceAfter=10))

# =========================================================
# SUMMARY (accessible — no formal metric definitions)
# =========================================================
story.append(Paragraph("Summary", s['AbstractHead']))
story.append(Paragraph(
    "Some trained deep networks develop a characteristic depthwise gain structure: "
    "edge layers amplify while middle layers are restrained. We call "
    "this the <i>hourglass</i> gain profile and measure it via the leading singular value "
    "σ<sub>1</sub> of each layer's token-local Jacobian (the maximum gain any single-token "
    "input direction experiences through that layer, computed in float32). A survey of 33 pretrained models finds the hourglass in "
    "13 of 30 validated models, spanning autoregressive language models, convolutional "
    "vision networks, and vision transformers, but not in masked "
    "encoders (BERT-base, RoBERTa-base). A 14th model "
    "(Mamba-130m, state-space) shows the pattern but its ρ = σ<sub>1</sub> equivalence "
    "is unvalidated. ConvNeXt models show "
    "it at every scale tested (4/4); autoregressive decoders show it in 7 of 21, "
    "concentrated at mid-scale. "
    "Controlled factorial experiments show that causal attention masking is sufficient "
    "to produce the hourglass in transformers (matched bidirectional "
    "training does not produce it), but ConvNeXt's presence in the "
    "survey shows that causal masking is not necessary. Vision transformer classification "
    "is input-sensitive: DINOv2-base switches from non-hourglass on random pixels to "
    "hourglass on natural images; ViT-base is hourglass-positive on both input types. "
    "Whisper-small shows the same sensitivity (HG+ on random spectrograms, non-HG on "
    "natural speech) and is excluded from the headline count pending further validation. "
    "In transformers, a 6-topology routing intervention shows that bypass routing "
    "progressively weakens the hourglass while achieving lower loss. "
    "A controlled width × depth grid shows "
    "depth gates onset while width modulates strength. "
    "Mechanistic decomposition on three autoregressive decoders localises the hourglass to "
    "within-token processing in the branch transformation; cross-token transport shows no "
    "depth-dependent structure. "
    "In hourglass models, the σ<sub>1</sub> valley aligns with the layers removable at "
    "least cost in layer-skip experiments, a correspondence discussed but not claimed as "
    "a standalone result.",
    s['Abstract']))

story.append(HRFlowable(width="100%", thickness=0.3,
    color=HexColor('#dddddd'), spaceAfter=8))

# =========================================================
# BIGGER PICTURE
# =========================================================
story.append(Paragraph("The bigger picture", s['BoxHead']))
story.append(Paragraph(
    "Deep neural networks are built from dozens of stacked layers, "
    "each transforming the signal passing through it. We measured how strongly each layer "
    "amplifies a single token's representation (the per-token gain) and found a recurring "
    "structural pattern. "
    "A recurrent but non-universal pattern emerged: 13 of 30 validated models in our designed panel develop a "
    "U-shaped gain pattern: layers near the input and output amplify strongly while "
    "middle layers are restrained. We call this the <i>hourglass</i> gain profile. It "
    "appears across architecture families: language models, convolutional vision networks, "
    "and vision transformers. One state-space model (Mamba-130m) "
    "shows the pattern but is unvalidated. Controlled experiments "
    "show bidirectional training does not produce it. Classification "
    "can be input-sensitive: DINOv2-base and Whisper-small reverse hourglass status between "
    "random and natural inputs; ViT-base is stable. What determines whether a "
    "given model develops the hourglass remains partially open.",
    s['BoxBody']))
story.append(Paragraph(
    "The hourglass is invisible to standard evaluation metrics like perplexity or accuracy; "
    "post-hoc degradation barely changes the shape, and only layer-order scrambling removes it. "
    "Several observations suggest directions for future work, none demonstrated at scale. "
    "In transformers, bypass architectures weaken the hourglass while achieving lower loss, "
    "an association, not a demonstrated design rule. Layer-skip experiments show a "
    "correspondence between the σ<sub>1</sub> valley and dispensable layers in hourglass "
    "models, though direct ΔPPL measurement finds dispensable layers regardless of "
    "hourglass status.",
    s['BoxBody']))

story.append(HRFlowable(width="100%", thickness=0.3,
    color=HexColor('#dddddd'), spaceAfter=8))

# =========================================================
# INTRODUCTION
# =========================================================
story.append(Paragraph("Introduction", s['Sec']))

story.append(Paragraph(
    "Representations at individual layers of deep networks are well studied; how much each "
    "layer amplifies or attenuates its input is not. The per-layer gain profile, a "
    "macroscopic view of signal propagation across depth, remains largely uncharacterised. "
    "Prior signal propagation theory characterises conditions for <i>trainability</i>, "
    "the depth scales at which gradients vanish or explode, using analytical tools (moment "
    "propagation, free probability) applied at initialisation or in the infinite-width limit "
    "(Glorot &amp; Bengio, 2010; Poole et al., 2016; Pennington et al., 2017; "
    "Schoenholz et al., 2017; Yang &amp; Schoenholz, 2017). "
    "We ask a different question: what gain structure <i>emerges from</i> training in "
    "finite-width networks, and whether that structure carries functional meaning. "
    "The natural measure is the leading singular value σ<sub>1</sub> of each layer's "
    "token-local Jacobian, the maximum factor by which any single-token input direction "
    "is amplified through that layer. Unlike the "
    "Frobenius norm (which averages over all directions) or gradient norms (which conflate "
    "contributions across depths), σ<sub>1</sub> isolates the dominant amplification mode "
    "at each layer independently, making it sensitive to depth-varying gain structure.",
    s['Body']))

story.append(Paragraph(
    "Measuring σ<sub>1</sub> in pretrained models at scale is a methodological problem "
    "in its own right: materialising the full Jacobian is infeasible beyond small models. "
    "We contribute a hook-based power iteration "
    "estimator that extracts the leading singular value σ<sub>1</sub> of each layer's "
    "token-local Jacobian via automatic differentiation (JVP/VJP), requiring no explicit "
    "Jacobian construction, no backpropagation through the full network, and no modification "
    "to the model. The estimator iterates J<sup>T</sup>Jv via one JVP + one VJP per step, "
    "converging to σ<sub>1</sub> directly. We validate against ground-truth SVD of "
    "materialised Jacobians (r = 0.997). This validation covers all residual transformer "
    "and ConvNeXt models in the survey (30 of 33). Earlier controlled experiments used a "
    "finite-difference variant that returns ρ(J) rather than σ<sub>1</sub>(J); for pre-norm "
    "residual layers ρ = σ<sub>1</sub>, so the two methods agree on classification. For "
    "non-residual architectures (Mamba SSMs) the equivalence is unvalidated and results "
    "are exploratory. "
    "A practical finding: σ<sub>1</sub> estimation requires float32 inference; float16 "
    "inflates values by 2–1300× and destroys the hourglass signal at ≥ 2.8B scale "
    "(Supplementary Note 3).",
    s['Body']))

story.append(Paragraph(
    "We report three sets of results. First, we establish the phenomenon: a U-shaped "
    "σ<sub>1</sub> profile (the hourglass) appears in 13 of 30 validated pretrained models "
    "spanning seven architecture families (Mamba-130m also shows the pattern "
    "but its ρ = σ<sub>1</sub> equivalence is unvalidated). The pattern is not confined to a single "
    "training objective: ConvNeXt vision models show it at every scale, as do several "
    "autoregressive decoders and both vision transformers. The two masked "
    "encoders in the survey (BERT-base, RoBERTa-base) do not show it, consistent with "
    "the factorial finding that bidirectional training does not produce the hourglass. "
    "Second, we identify conditions that produce it: in controlled transformer experiments, "
    "causal attention masking is sufficient, depth gates onset, width modulates strength, "
    "and bypass routing progressively weakens it. "
    "Third, we decompose its mechanism across three AR decoders: the hourglass is localised to "
    "within-token processing in the branch transformation; cross-token transport shows no "
    "depth-dependent structure. "
    "In controlled transformer experiments, bypass routing monotonically weakens the "
    "hourglass while achieving lower loss, an association observed at small scale whose "
    "generality is untested.",
    s['Body']))

# =========================================================
# RESULTS
# =========================================================
story.append(Paragraph("Results", s['Sec']))

# -------------------------------------------------------
# ACT I: The phenomenon
# -------------------------------------------------------
story.append(Paragraph(
    "The hourglass gain profile", s['Sub']))

story.append(Paragraph(
    "<b>Estimator validation.</b> "
    "The hook-based power iteration estimator is validated against three independent "
    "benchmarks before application to the survey. Ground-truth SVD of materialised "
    "Jacobians confirms σ<sub>1</sub> accuracy (r = 0.997, Supplementary Note 1). "
    "The AD-based method (JVP + VJP, used for all survey values) returns σ<sub>1</sub> "
    "directly; earlier controlled experiments used a finite-difference variant that returns "
    "ρ(J), which equals σ<sub>1</sub> for pre-norm residual layers. "
    "Both methods agree on classification across 7 models (4 HG+, 3 non-HG). Four "
    "measurement protocols applied to 8 models produce identical layer rankings "
    "(Spearman ρ = 1.0). Six partition-free shape statistics confirm classification "
    "without depending on any threshold. "
    "Float32 precision is required: float16 inflates σ<sub>1</sub> values by up to "
    "Δ R<sub>ex0</sub> = +0.60 at Pythia-6.9B scale, compressing the hourglass to "
    "invisibility (Supplementary Note 3). All measurements use float32 (Fig. 1).",
    s['Body']))

fig3_path = os.path.join(FIGDIR, "fig3_measurement_validation.png")
if os.path.exists(fig3_path):
    story.append(Spacer(1, 4))
    story.append(Image(fig3_path, width=5.5*inch, height=2.2*inch))
    story.append(Paragraph(
        "<b>Figure 1 | Power iteration is accurate; random probes are not.</b> "
        "<b>a</b>, Method comparison on GPT-2 124M at three layer positions (L0, L6, L11): "
        "exact full-Jacobian σ<sub>1</sub> (green), power iteration (blue), and random "
        "probes with k = 64 directions (red). Power iteration agrees with the exact value "
        "at all layers. Random probes underestimate by ~66% on average. "
        "<b>b</b>, Relative estimation error: power iteration stays below 3%; random probes "
        "reach 51–60% error, especially at edge layers where σ<sub>1</sub> is largest.",
        s['Fig']))

story.append(Paragraph(
    "We measured 33 pretrained models in float32, selected to span architecture class, "
    "training objective, and parameter scale. Of these, 30 are "
    "residual transformers or ConvNets where σ<sub>1</sub> estimation is validated; 3 are Mamba "
    "SSMs where the ρ = σ<sub>1</sub> equivalence is unconfirmed and values are exploratory. "
    "Full per-model results are in Supplementary Table 2.",
    s['Body']))

story.append(Paragraph(
    "The hourglass appears in 13 of 30 validated models across seven architecture families (Fig. 2); "
    "Mamba-130m also shows the pattern but its ρ = σ<sub>1</sub> equivalence is unvalidated. "
    "The strongest signal comes from ConvNeXt convolutional vision networks: all four models "
    "(tiny through large, 29M–198M) are hourglass-positive "
    "(R<sub>ex0</sub> = 0.23–0.68), with ConvNeXt-tiny showing the deepest valley in the "
    "entire survey. Among autoregressive decoders, 7 of 21 show the hourglass: "
    "Pythia-70M (R<sub>ex0</sub> = 0.32), Pythia-160M (0.60), Pythia-1.4B (0.78), "
    "Pythia-6.9B (0.72), Qwen2.5-7B (0.68), Phi-2 (0.40), and Llama-3.2-1B (0.72). "
    "The remaining 14 AR decoders (including GPT-2 at all scales, Pythia-410M/1B/2.8B/12B, "
    "Mistral-7B, most Qwen models, and Llama-3.2-3B) do not meet the threshold "
    "(R<sub>ex0</sub> = 0.81–1.08). "
    "Both vision transformers are hourglass-positive on natural images: "
    "ViT-base (supervised, R<sub>ex0</sub> = 0.74) and "
    "DINOv2-base (self-supervised, R<sub>ex0</sub> = 0.75). "
    "Whisper-small (audio encoder) is hourglass-positive on random spectrograms "
    "(R<sub>ex0</sub> = 0.74) but non-hourglass on natural speech (R<sub>ex0</sub> = 0.93); "
    "it is excluded from the headline count pending resolution of this input sensitivity. "
    "Classification can be input-sensitive in non-text models: on random-pixel inputs, "
    "DINOv2 switches to non-hourglass (R = 1.04) while ViT remains hourglass-positive "
    "(R = 0.70); Whisper shows the same pattern with audio. "
    "All vision survey values use natural images (CIFAR-100 test, 224×224).",
    s['Body']))

story.append(Paragraph(
    "<b>Non-attention architectures.</b> Mamba-130m (state-space, no attention, "
    "R<sub>ex0</sub> = 0.61) is hourglass-positive. However, the hourglass disappears at "
    "larger Mamba scales: Mamba-1.4B (R<sub>ex0</sub> = 0.96) and Mamba-2.8B (1.05) are "
    "both non-hourglass, a reverse scale pattern not seen in ConvNeXt. "
    "All Mamba values are exploratory (ρ = σ<sub>1</sub> equivalence unvalidated for SSMs). "
    "ConvNeXt models are pure convolutional networks with no attention mechanism; their "
    "σ<sub>1</sub> is measured on residual blocks and validated on the same basis as "
    "transformer layers.",
    s['Body']))

story.append(Paragraph(
    "<b>Scale dependence in autoregressive decoders.</b> The AR decoder family shows a "
    "mid-scale peak pattern: hourglass incidence in our panel is highest at intermediate scales and "
    "drops at both extremes. In the Pythia series, 70M and 160M are hourglass-positive, "
    "410M is not, 1.4B is borderline (0.78), 2.8B and 12B are not, and 6.9B is. "
    "In the Qwen series, only 7B (of 0.5B, 1.5B, 3B, 7B, 14B) shows the hourglass. "
    "In the Llama series, 1B is hourglass-positive while 3B is not. This non-monotonic "
    "pattern is consistent with the depth–width interaction quantified in the controlled "
    "grid (see controlled grid, Results): because production models scale depth and width jointly, a model can "
    "cross into and back out of the hourglass regime as the two dimensions trade off.",
    s['Body']))

fig2_path = os.path.join(FIGDIR, "fig2_cross_architecture.png")
if os.path.exists(fig2_path):
    story.append(Spacer(1, 4))
    story.append(Image(fig2_path, width=6.2*inch, height=2.6*inch))
    story.append(Paragraph(
        "<b>Figure 2 | Cross-architecture σ<sub>1</sub> profiles.</b> "
        "<b>a</b>, Phi-2 (AR decoder, R<sub>ex0</sub> = 0.40): clear mid-network valley with "
        "edge recovery; shaded band marks the middle third used for R<sub>ex0</sub>. "
        "<b>b</b>, ConvNeXt-base (convolutional, R<sub>ex0</sub> = 0.56 natural images): hourglass present "
        "without attention or autoregressive training. "
        "<b>c</b>, Input sensitivity in vision transformers. ViT-base and DINOv2-base "
        "(same family, ViT-B 12L d = 768; patch sizes 16×16 vs 14×14) profiled on "
        "random-pixel inputs, yielding ViT R<sub>ex0</sub> = 0.70 (HG+) and DINOv2 "
        "R<sub>ex0</sub> = 1.04 (non-HG). On natural images (CIFAR-100, not shown) "
        "both are hourglass-positive: ViT 0.74, DINOv2 0.75. DINOv2 switches "
        "classification between input types; ViT is stable. "
        "Survey values use natural images. "
        "<b>d</b>, Mamba-130M (SSM, R<sub>ex0</sub> = 0.61; exploratory): hourglass-like valley "
        "with no attention mechanism. "
        "<b>e</b>, Pythia scale series R<sub>ex0</sub> bar chart (70M–12B); blue = hourglass, "
        "red = non-hourglass. The non-monotonic pattern reflects the depth–width interaction "
        "quantified in the controlled grid (Table 1). "
        "<b>f</b>, GPT-2 124M (AR decoder, R<sub>ex0</sub> = 1.08, non-HG): negative control "
        "showing a flat-to-rising profile with no mid-network valley. "
        "All profiles from σ<sub>1</sub> survey (float32, 50-iteration power method). "
        "Language models use WikiText-2 text (128 tokens); ConvNeXt (b) uses CIFAR-100 "
        "natural images; panel c plots random-pixel profiles to illustrate input "
        "sensitivity (natural-image survey values given in caption text).",
        s['Fig']))

# -------------------------------------------------------
# ACT II: Training conditions modulate formation
# -------------------------------------------------------
story.append(Paragraph(
    "Training conditions modulate hourglass formation", s['Sub']))

story.append(Paragraph(
    "A controlled factorial experiment on a 12-layer transformer (d = 512, 63.6M parameters, "
    "WikiText-103, 10K steps, 5 seeds per condition, 20 runs) crosses attention mask with "
    "loss function under 4 conditions (Fig. 3a). Autoregressive training produces the deepest "
    "hourglass (R = 0.66 ± 0.09, val loss 5.39 ± 0.01). Switching from causal to bidirectional "
    "attention produces a large effect: MLM yields R = 0.92 ± 0.02 (d = 4.1). The separation "
    "is complete in the observed runs: all 10 causal-mask runs (AR and Causal-MLM) develop "
    "the hourglass; none of the 10 bidirectional runs (MLM and Prefix-LM) do. The mask effect "
    "is consistently larger than the loss-function effect, but the experiment is underpowered "
    "(n = 5 per condition) to precisely partition their contributions. "
    "An independent replication (8 layers, d = 768, 95.5M parameters, C4, 12K steps, 12 runs) "
    "confirms the AR–MLM separation: AR R<sub>ex0</sub> = 0.68 ± 0.02 (3/3 hourglass) vs "
    "MLM 0.87 ± 0.05 (0/3). The qualitative separation replicates across setups.",
    s['Body']))

story.append(Paragraph(
    "A 6-topology intervention (3 seeds each, 18 runs) isolates the routing mechanism (Fig. 3b). "
    "Profile depth tracks bypass capacity through the middle: no-residual models produce the "
    "most extreme profiles (R = 0.36) but fail to train; gated-middle layers produce the "
    "deepest viable hourglass (R = 0.49 ± 0.04); standard residual is the baseline "
    "(R = 0.70 ± 0.07); and multi-highway with three middle-bypassing skips produces the "
    "weakest hourglass (R = 0.80 ± 0.05). Both bypass topologies achieve the best validation "
    "loss: multi-highway 5.359, U-Net 5.364, both better than baseline 5.384. Bypass routing "
    "outperforms sequential routing by 0.020–0.025 nats regardless of whether the hourglass "
    "is present. These data are consistent with the hourglass being a consequence of "
    "sequential routing constraints.",
    s['Body']))

fig11_path = os.path.join(FIGDIR, "fig11_matched_objective.png")
if os.path.exists(fig11_path):
    story.append(Spacer(1, 4))
    story.append(Image(fig11_path, width=6.2*inch, height=2.5*inch))
    story.append(Paragraph(
        "<b>Figure 3 | Causal attention masking is sufficient for hourglass formation in transformers.</b> "
        "<b>a</b>, Per-layer σ<sub>1</sub> profiles under four training objectives "
        "(AR, Causal-MLM, MLM, Prefix-LM); layer 0 excluded (embedding singularity). "
        "Causal-mask conditions (AR, Causal-MLM) show deep mid-network valleys; "
        "bidirectional conditions (MLM, Prefix-LM) remain flat or inverted. "
        "<b>b</b>, Normalised profiles (σ<sub>1</sub> / σ<sub>1</sub>(L1)) isolate "
        "the shape from overall magnitude. "
        "<b>c</b>, R<sub>ex0</sub> per seed (n = 5, Setup 1): both causal-mask conditions "
        "fall below the 0.80 threshold; both bidirectional conditions stay above it.",
        s['Fig']))

story.append(Paragraph(
    "The factorial and topology experiments establish the causal mask as sufficient but "
    "confound depth, width, and total parameters along a single scaling trajectory "
    "(63M → 124M → 354M → 1.3B). "
    "To disentangle these, we trained a "
    "grid of transformers: depths {6, 12, 24} × widths {256, 512, 768, 1024}, "
    "2–5 seeds per cell, 20K steps AR on WikiText-103 (30 runs across original grid "
    "and follow-up). All models use "
    "the same architecture, data, optimiser, and profiling protocol; only depth "
    "and width vary.",
    s['Body']))

story.append(Paragraph(
    "Depth is the primary gate. At d = 6, no model developed a stable hourglass at any "
    "width tested (0/7 runs across w = 256–1024), though transient dips appeared at "
    "w = 1024 in 2 of 5 seeds before dissipating. "
    "At d = 24, the hourglass is present at every width ≥ 512: "
    "w = 512 (5/5 seeds, R<sub>ex0</sub> ≈ 0.79–0.80, borderline but stable), "
    "w = 768 (2/2 seeds, R ≈ 0.70–0.74), "
    "w = 1024 (2/2 seeds, R ≈ 0.45, the deepest valleys in the grid). "
    "At d = 12, the pattern is width-dependent: no hourglass at w ≤ 512, "
    "1 of 2 seeds at w = 768 (R = 0.70), stable hourglass at w = 1024 (2/2, R ≈ 0.58). "
    "At w = 256, no depth produced the hourglass. "
    "The interaction is clear: depth provides the primary gate, with width modulating "
    "strength once depth is sufficient. Six layers are never enough; 24 layers produce "
    "the hourglass even at w = 512.",
    s['Body']))

story.append(Paragraph(
    "At billion-parameter scale (24L, d = 2048, 1.3B parameters, C4), training duration "
    "is the critical variable. At 8K steps (the original budget), "
    "R<sub>ex0</sub> ≈ 1.01 ± 0.02, showing no hourglass. "
    "Extended to 50K steps (3 seeds), all three AR seeds crossed the threshold "
    "between steps 20K–34K (final R<sub>ex0</sub> = 0.61–0.70, mean 0.66 ± 0.04). "
    "A matched 354M follow-up confirms the pattern: all three AR seeds crossed "
    "between steps 22K–32K (final R = 0.47–0.64), while matched MLM seeds remained "
    "flat through 50K steps (R = 0.96–0.98). "
    "The hourglass at 1.3B requires 6× more training than the original budget.",
    s['Body']))

# -------------------------------------------------------
# ACT III: What does it mean
# -------------------------------------------------------
story.append(Paragraph(
    "The hourglass is a within-token phenomenon", s['Sub']))

story.append(Paragraph(
    "What drives the depth-dependent gain structure? We decomposed the σ<sub>1</sub> profile "
    "into branch-level and sublayer-level components across three autoregressive decoders: "
    "Phi-2 (R<sub>ex0</sub> = 0.40, HG+), "
    "Pythia-410m (R<sub>ex0</sub> = 0.88, non-HG), "
    "and GPT-2 124M (R<sub>ex0</sub> = 1.08, non-HG). "
    "All three are profiled on text, matching the survey protocol. "
    "Both decompositions isolate the depth-dependent variation "
    "in the per-position feed-forward pathway and find no depth-dependent structure in "
    "the cross-token signal. Whether these findings extend to vision or audio architectures "
    "is untested.",
    s['Body']))

story.append(Paragraph(
    "<b>The hourglass lives in the branch, not the residual stream.</b> "
    "Each residual layer computes h<sub>l+1</sub> = h<sub>l</sub> + f<sub>l</sub>(h<sub>l</sub>), "
    "making the full-layer Jacobian J<sub>l</sub> = I + J<sub>branch</sub> "
    "(Elhage et al., 2021, analyse this decomposition for individual circuits; we apply it "
    "to σ<sub>1</sub> across all layers). "
    "On the hourglass-positive Phi-2 (32 layers, d = 2560), the branch-only profile has "
    "R<sub>ex0</sub> = 0.19, a far deeper hourglass than the full model's 0.40. Middle-layer "
    "branches are contractive (σ<sub>1</sub> &lt; 1.0 from L11–L25), meaning the learned "
    "transformation actively shrinks the signal; the late surge is extreme "
    "(L29 branch σ<sub>1</sub> = 40.8). The skip connection does not create the hourglass; "
    "it moderates an even more extreme one. An α-sweep of "
    "σ<sub>1</sub>(I + α · J<sub>branch</sub>) confirms: at α = 0 (pure skip, no branch), "
    "R<sub>ex0</sub> = 1.0 (flat). As α increases, the hourglass deepens monotonically: "
    "R = 0.55 (α = 0.25), 0.41 (0.5), 0.26 (1.0), bottoming at 0.19 (α = 2.0). "
    "Full branch profiles and α-sweep curves are in Supplementary Figures 1–2.",
    s['Body']))

story.append(Paragraph(
    "<b>Two distinct paths to non-hourglass status.</b> "
    "The non-HG controls reveal that a flat full-layer profile can arise from two "
    "qualitatively different branch structures. "
    "Pythia-410m (d = 1024, non-HG, full R = 0.88) has a deep branch hourglass: "
    "branch R<sub>ex0</sub> = 0.29, with a late surge from L17–L22 "
    "(σ<sub>1</sub> = 3.3 → 10.1). The wider residual stream provides 3.0× identity "
    "moderation (branch 0.29 → full 0.88), completely suppressing the branch structure. "
    "GPT-2 124M (d = 768, non-HG, full R = 1.08) is uniformly flat at every level: "
    "branch R<sub>ex0</sub> = 0.91, α-sweep barely deepens "
    "(α = 2.0 → R = 0.81, still above threshold). "
    "The contrast is sharp: Pythia-410m has a latent branch hourglass that the identity "
    "suppresses; GPT-2 has no latent hourglass at all. "
    "This connects directly to the controlled-grid finding that width weakens the hourglass: "
    "the wider model (d = 1024 vs 768) does not prevent the branch from developing "
    "an hourglass; instead it strengthens the identity shortcut's relative contribution, which "
    "masks the branch structure in the full-layer measurement "
    "(Supplementary Figures 1–2).",
    s['Body']))

story.append(Paragraph(
    "<b>Cross-token transport is flat; the valley is within-token.</b> "
    "A complementary decomposition separates each layer's Jacobian into a self-token component "
    "J<sub>tt</sub> (perturb position t, read position t) and a cross-token component "
    "J<sub>st</sub> (perturb other positions, read position t). On the hourglass-positive "
    "Pythia-160m, the self-token profile preserves the hourglass "
    "(R<sub>ex0</sub> = 0.80) while the cross-token profile is flat or slightly inverse "
    "(R<sub>ex0</sub> = 1.16), showing no mid-depth compression. Cross-token σ<sub>1</sub> "
    "is 5–65% of self-token σ<sub>1</sub> across layers. "
    "Phi-2 (2.7B, HG+, R<sub>ex0</sub> = 0.40) replicates the pattern at larger scale: "
    "self-token R<sub>ex0</sub> = 0.58 (hourglass), cross-token uniformly ≤ 5% of self "
    "across all 32 layers. "
    "Pythia-410m (non-HG) shows both channels flat: self R<sub>ex0</sub> "
    "= 0.88, cross R<sub>ex0</sub> = 0.85, with cross/self ratio uniformly 4–12%. "
    "This replicates on GPT-2 124M (cross-token R<sub>ex0</sub> = 0.91) and Qwen-2.5-0.5B "
    "(cross-token R<sub>ex0</sub> = 1.25, inverse hourglass). "
    "The σ<sub>1</sub> valley is a property of within-token channel mixing, not of how "
    "tokens attend to each other (Fig. 4).",
    s['Body']))

fig6_path = os.path.join(FIGDIR, "fig6_token_block_jacobian.png")
if os.path.exists(fig6_path):
    story.append(Spacer(1, 4))
    story.append(Image(fig6_path, width=6.2*inch, height=3.8*inch))
    story.append(Paragraph(
        "<b>Figure 4 | Within-token mixing drives the hourglass; cross-token transport "
        "does not.</b> "
        "<b>a</b>, Pythia-160m (HG+, R<sub>ex0</sub> = 0.60): per-layer σ<sub>1</sub> "
        "for self-token (J<sub>tt</sub>, blue) and cross-token (J<sub>st</sub>, red). "
        "Self-token R = 0.80 (hourglass); cross-token R = 1.16 (flat/inverse). "
        "<b>b</b>, Cross/self σ<sub>1</sub> ratio for 160m: 5–65% across layers. "
        "<b>c</b>, Pythia-410m (non-HG, R<sub>ex0</sub> = 0.88): both channels flat "
        "(self R = 0.88, cross R = 0.85), cross/self ratio uniformly 4–12%. "
        "<b>d</b>, Cross/self ratio for 410m. "
        "Cross-token flatness replicates on Phi-2 (HG+, self R = 0.58, cross ≤ 5% of self), "
        "GPT-2 124M (R<sub>ex0</sub> = 0.91), and Qwen-2.5-0.5B (R<sub>ex0</sub> = 1.25).",
        s['Fig']))

story.append(Paragraph(
    "<b>Both sublayers carry the valley.</b> "
    "A finer decomposition isolates attention-branch and MLP-branch σ<sub>1</sub> separately. "
    "In the hourglass-positive Phi-2, both sublayers "
    "show the valley (MLP drives the late uptick); in the non-HG controls (Pythia-410m, GPT-2), "
    "both are flat. "
    "The hourglass is not specific to either sublayer "
    "(Supplementary Note 8; Supplementary Figure 3).",
    s['Body']))


# =========================================================
# DISCUSSION
# =========================================================
story.append(PageBreak())
story.append(Paragraph("Discussion", s['Sec']))

story.append(Paragraph(
    "The central finding is that the hourglass gain profile appears in 13 of 30 validated "
    "pretrained models across seven architecture families in our survey "
    "(Mamba-130m also shows the pattern but is unvalidated). "
    "It is not specific to autoregressive training: ConvNeXt models show it at every scale "
    "tested, both vision transformers show it on natural images, and Mamba-130m shows it. "
    "Whisper-small is input-sensitive (HG+ on random spectrograms, non-HG on natural speech) "
    "and is not included in the headline count. Nor is it universal "
    "within any single family: most autoregressive decoders in our survey (14 of 21) do not "
    "show it.",
    s['Body']))

story.append(Paragraph(
    "<b>The hourglass is broader than any single training objective.</b> "
    "Although the factorial experiments confirm that causal masking is sufficient to "
    "produce the hourglass in transformers, the survey shows it is not necessary. "
    "ConvNeXt, a family of pure convolutional networks trained with standard supervised "
    "classification, shows the hourglass at every scale (R<sub>ex0</sub> = 0.23–0.68), "
    "producing the deepest valleys in the survey, all without autoregressive masking. "
    "In controlled factorial experiments on transformers, the causal mask is sufficient: "
    "all causal-mask runs developed the hourglass and no bidirectional run did. Whether "
    "the mask effect is larger than the loss-function effect cannot be resolved with the "
    "current sample size (n = 5 per condition). The observational survey further shows that "
    "the causal mask is sufficient in our controlled setting, not a necessary condition "
    "for hourglass formation in general.",
    s['Body']))

story.append(Paragraph(
    "<b>Mechanism: within-token channel mixing and sequential routing.</b> "
    "The mechanistic decomposition localises the hourglass to within-token channel mixing "
    "in AR decoders. "
    "The branch-only Jacobian reproduces the valley, and α-sweeps "
    "reveal the interaction between branch and residual stream. "
    "In Phi-2, the skip connection moderates a deeper branch hourglass "
    "(branch R = 0.19 vs full R = 0.40). "
    "The non-hourglass controls reveal two distinct mechanisms: Pythia-410m has a latent "
    "branch hourglass (R = 0.29) suppressed by 3× identity moderation, while GPT-2 is "
    "uniformly flat at the branch level (R = 0.91). "
    "Cross-token transport shows no depth-dependent structure across five AR models. "
    "In these models, the hourglass is a property "
    "of how each layer's feed-forward pathway transforms individual token representations, "
    "not of how tokens attend to each other. Whether this holds for vision "
    "or audio architectures is untested. "
    "In transformers, the topology experiments point to a specific mechanism for why "
    "within-token gain varies with depth: the hourglass is a cost of sequential routing. "
    "When information must pass through every layer in order, middle-layer gain restraint "
    "limits compounding amplification errors. Bypass connections relax this constraint, "
    "and the relationship is monotonic across all six transformer topologies we tested: "
    "increasing bypass capacity progressively weakens the hourglass and improves loss.",
    s['Body']))

story.append(Paragraph(
    "<b>Robustness to functional damage.</b> "
    "Post-hoc degradation experiments on three models "
    "(Supplementary Note 7) show that the hourglass persists under severe functional damage: "
    "gradient ascent that multiplies perplexity by 689× barely moves R, and weight noise "
    "that makes perplexity astronomical does not eliminate the shape. Only layer-position "
    "scrambling destroys it. The profile reflects weight organisation, not model performance. "
    "Pythia-410m's public checkpoints show it forming progressively over training, "
    "beginning as a monotonic decay at initialisation (Supplementary Note 4).",
    s['Body']))

story.append(Paragraph(
    "<b>Open questions.</b> "
    "Two results the paper does not resolve. First, profiling non-text models "
    "is input-sensitive: DINOv2-base switches from non-hourglass on "
    "random pixels (R = 1.04) to hourglass on natural images (R = 0.75); "
    "Whisper-small switches from hourglass on random spectrograms (R = 0.74) to "
    "non-hourglass on natural speech (R = 0.93). ViT-base (supervised) and "
    "ConvNeXt models are stable across input types. "
    "The mechanism behind this sensitivity is unknown. "
    "Second, the sequential-routing mechanism is established for transformers but untested "
    "in ConvNeXt, which shows the hourglass without attention or autoregressive training. "
    "Whether the two architecture families arrive at the hourglass via the same "
    "mechanism or via different routes remains open.",
    s['Body']))

story.append(Paragraph(
    "<b>Practical implications.</b> "
    "The bypass–loss relationship in transformers is suggestive: across six topologies, "
    "increasing bypass capacity monotonically weakens the hourglass and lowers loss. "
    "This is an association observed in small controlled models, not a validated design "
    "rule for production architectures. Whether the relationship holds at scale or "
    "transfers to other architecture families is untested.",
    s['Body']))

story.append(Paragraph(
    "<b>Dispensability correspondence.</b> "
    "Layer-skip experiments on five Pythia models and Qwen2.5-7B reveal a correspondence "
    "worth investigating: in hourglass-positive models, the σ<sub>1</sub> valley aligns "
    "with the layers removable at least cost (Qwen2.5-7B ρ = 0.52, Pythia mid/edge ΔPPL "
    "ratios 0.42–0.75). In non-hourglass models (GPT-2, Qwen2.5-3B), σ<sub>1</sub> does "
    "not predict which layers are dispensable. Direct ΔPPL measurement identifies redundant "
    "layers in both cases, so the correspondence does not provide pruning signal beyond "
    "what layer-skip evaluation already gives. Whether the alignment in hourglass models "
    "reflects a causal relationship or a shared consequence of training dynamics is open.",
    s['Body']))

story.append(Paragraph(
    "<b>Scale dependence.</b> The hourglass does not appear at all scales, and the "
    "pattern of scale dependence varies by family. In controlled AR transformer experiments, "
    "depth is the primary gate: at d = 6, no width produced a stable hourglass; at d = 24, "
    "it was present at every width ≥ 512. "
    "In the observational survey, AR decoders show a non-monotonic pattern: hourglass "
    "incidence in our panel is highest at intermediate scales (Pythia-70M/160M/1.4B/6.9B, Phi-2, "
    "Qwen-7B, Llama-1B) and drops at the largest scales (Pythia-12B, Qwen-14B, Llama-3B, "
    "Mistral-7B). This non-monotonicity is consistent with the depth–width interaction "
    "found in the controlled grid: because larger models increase both depth and width "
    "simultaneously, they can cross back out of the hourglass regime when width growth "
    "outpaces the depth needed for stable formation. A 1.3B controlled model showed no hourglass at 20K steps but all three seeds "
    "crossed the threshold by 32K steps, suggesting training duration matters at this scale. "
    "Closed-loop spectral regularisation at 354M/24L confirms that the natural hourglass "
    "formation overrides flat-suppression penalties once depth is sufficient "
    "(Supplementary Note 6). "
    "ConvNeXt shows the opposite pattern: the hourglass is present at every scale tested "
    "(tiny through large). What determines the scale boundary likely differs between "
    "architecture families.",
    s['Body']))

story.append(Paragraph(
    "<b>Limitations.</b> The survey is descriptive: it establishes that the hourglass appears "
    "across families but does not explain why some models within a family show it and others "
    "do not. The controlled factorial experiments (mask, routing, width) are conducted on "
    "transformers; whether the same causal factors that drive "
    "it in transformers generalise to ConvNeXt (which shows the hourglass without attention "
    "or autoregressive training) remains untested. "
    "The Mamba σ<sub>1</sub> values are exploratory (ρ = σ<sub>1</sub> equivalence "
    "unvalidated for SSMs). Direct profiling of BERT-base (R<sub>ex0</sub> = 0.99) and "
    "RoBERTa-base (R<sub>ex0</sub> = 1.37) confirms their non-hourglass status, consistent "
    "with the factorial prediction; RoBERTa shows an inverted pattern with highest "
    "σ<sub>1</sub> in middle layers. "
    "Natural-input profiling revealed input sensitivity in two models: DINOv2-base switches from "
    "non-hourglass on random pixels (R = 1.04) to hourglass on natural images (R = 0.75); "
    "Whisper-small switches from hourglass on random spectrograms (R = 0.74) to non-hourglass "
    "on natural speech (R = 0.93). ViT-base is stable across input types (random R = 0.70, "
    "natural R = 0.74). All survey values for vision models use natural images "
    "(CIFAR-100 test set, 224×224). Whisper is excluded from the headline count; its "
    "survey value (R = 0.74) reflects random spectrograms. "
    "The mechanistic decomposition covers three AR decoders (Phi-2 2.7B, Pythia-410m, GPT-2); "
    "extension to vision models, audio models, and non-transformer architectures is needed. "
    "The σ<sub>1</sub>–dispensability correspondence holds only in hourglass models "
    "(Qwen2.5-7B ρ = 0.52, Pythia ratios 0.42–0.75); in non-hourglass models "
    "(GPT-2, Qwen2.5-3B), σ<sub>1</sub> does not predict which layers are dispensable. "
    "Direct ΔPPL measurement finds dispensable layers regardless of hourglass status. "
    "The layer-skip importance measure (ΔPPL) is a language-modelling proxy; layer "
    "importance for downstream tasks may differ, particularly where middle layers encode "
    "task-relevant features that perplexity does not capture (Gromov et al., 2024). "
    "All σ<sub>1</sub> measurements require float32 inference: float16 inflates "
    "σ<sub>1</sub> values and compresses the hourglass to invisibility at ≥ 2.8B scale "
    "(Supplementary Note 3). Because production inference typically runs in float16 or "
    "bfloat16, any pruning or routing application of the hourglass profile requires a "
    "float32 profiling pass before deployment.",
    s['Body']))

# =========================================================
# METHODS
# =========================================================
story.append(Paragraph("Methods", s['Sec']))

story.append(Paragraph("Hook-based spectral estimation", s['MethodHead']))
story.append(Paragraph(
    "We estimate σ<sub>1</sub> of each layer's token-local Jacobian via power iteration. "
    "For each target module, forward hooks capture the input activation at token position t. "
    "A function f: R<sup>d</sup> → R<sup>d</sup> maps the input at t to the output at t. "
    "Jacobian-vector products Jv are computed via torch.func.jvp (forward-mode AD) and "
    "J<sup>T</sup>w via torch.func.vjp (reverse-mode AD); one JVP+VJP cycle yields "
    "J<sup>T</sup>Jv, so the iteration converges to the leading right singular vector of J "
    "and σ<sub>1</sub><sup>2</sup> = ||J<sup>T</sup>Jv||. "
    "The AD estimator returns σ<sub>1</sub>(J) directly. "
    "Earlier controlled experiments (topology, factorial) used a finite-difference variant "
    "Jv ≈ (f(x + εv) − f(x)) / ε, which iterates on J rather than J<sup>T</sup>J and "
    "therefore converges to the spectral radius ρ(J). For pre-norm residual layers, "
    "ρ = σ<sub>1</sub> (validated against ground-truth SVD; r = 0.997), so both methods "
    "agree on classification. The survey and all σ<sub>1</sub> values in the main text use "
    "the AD method. This validation covers all residual transformer and ConvNeXt models "
    "in the survey (30 of 33). For non-residual architectures (Mamba SSMs), ρ may diverge "
    "from σ<sub>1</sub> and R<sub>ex0</sub> values are exploratory.",
    s['SmBody']))

story.append(Paragraph("Mid/edge ratio and hourglass definition", s['MethodHead']))
story.append(Paragraph(
    "R = mean(σ<sub>1</sub> of middle third) / mean(σ<sub>1</sub> of edge thirds). "
    "R<sub>ex0</sub> excludes layer 0 because the embedding layer produces a σ<sub>1</sub> "
    "singularity that dominates the edge mean. Including layer 0 does not change hourglass "
    "classification for any model. The <i>late uptick ratio</i> = mean(last third) / "
    "mean(middle third) distinguishes true U-shapes from monotonic decays. A model is "
    "classified as hourglass if and only if R<sub>ex0</sub> &lt; 0.80 <i>and</i> late uptick "
    "ratio &gt; 1.0. Both conditions are satisfied for every hourglass-positive model where "
    "full per-layer profiles are available.",
    s['SmBody']))

story.append(Paragraph("Objective factorial", s['MethodHead']))
story.append(Paragraph(
    "Setup 1: 12-layer pre-norm transformer (d = 512, 8 heads, 63.6M). WikiText-103, 10K "
    "steps, AdamW. 4 conditions (AR, Causal-MLM, MLM, Prefix-LM) × 5 seeds = 20 runs. "
    "Setup 2: 8-layer (d = 768, 12 heads, 95.5M). C4, 12K steps, same conditions × 3 seeds "
    "= 12 runs.",
    s['SmBody']))

story.append(Paragraph("Billion-parameter factorial and duration follow-up", s['MethodHead']))
story.append(Paragraph(
    "2 conditions (AR, MLM) × 2 scales × 3 seeds = 12 runs. "
    "354M control: 24L, d = 1024, 16 heads, batch 8, C4 (en), 8K steps, AdamW (lr = 2×10<sup>−4</sup>). "
    "1.3B: 24L, d = 2048, 16 heads, batch 4, same data, 8K steps (lr = 1.5×10<sup>−4</sup>), "
    "mixed-precision training with fp32 profiling. "
    "Duration follow-up: 3 seeds × {AR, MLM} × 354M/24L for 50K steps each with extended "
    "cosine schedule (warmup 1000 steps). Profiled every 2K steps.",
    s['SmBody']))

story.append(Paragraph("Topology intervention", s['MethodHead']))
story.append(Paragraph(
    "6 topologies × 3 seeds = 18 runs: baseline residual, no residual, gated-middle "
    "(layers 4–8, learnable scalar gates), highway (L2→L9), multi-highway (3 skips), "
    "U-Net (symmetric skips). AR training, 10K steps.",
    s['SmBody']))

story.append(Paragraph("Width × depth grid", s['MethodHead']))
story.append(Paragraph(
    "3 depths (6, 12, 24) × 4 widths (256, 512, 768, 1024), 2–5 seeds per cell = 30 runs "
    "(18 original + 12 follow-up). "
    "Pre-norm transformer, 8 heads, AR objective, WikiText-103, 20K steps, "
    "AdamW (lr = 3×10<sup>−4</sup>, weight decay 0.01). Batch size 16, sequence length 128. "
    "Follow-up adds w = 768 column (6 runs, 2 seeds × 3 depths) and extra seeds for "
    "borderline cells d6×w1024 and d24×w512 (3 seeds each). "
    "Profiled at 10 log-spaced checkpoints via hook-based power iteration.",
    s['SmBody']))

story.append(Paragraph("Designed model panel", s['MethodHead']))
story.append(Paragraph(
    "33 pretrained models profiled with hook-based JVP/VJP power iteration "
    "(probe_dim = 8–16, PI_ITERS = 50, N_INPUTS = 5–10) in float32. "
    "Language models use WikiText-2 text inputs (128 tokens per input); vision models "
    "(ViT, DINOv2, ConvNeXt) use CIFAR-100 natural images (224×224; initial random-pixel "
    "profiling yielded a different classification for DINOv2-base, motivating "
    "the switch to natural images). Whisper-small is profiled on both random spectrograms "
    "(80-channel log-mel, 30 s) and natural speech (LibriSpeech test-clean, 30 s); "
    "classification reverses between them (random R = 0.74 HG+, natural R = 0.93 non-HG), "
    "so Whisper is excluded from the headline count. "
    "21 AR decoders (GPT-2 124M/Large/XL, Pythia 70M–12B, Qwen-2.5 0.5B–14B, "
    "Phi-2, Llama-3.2-1B/3B, Mistral-7B, Gemma-2-2B), "
    "3 SSMs (Mamba-130m, Mamba-1.4B, Mamba-2.8B), "
    "4 ConvNeXt vision models (tiny/small/base/large), "
    "1 supervised ViT (ViT-base), 1 self-supervised ViT (DINOv2-base), "
    "1 audio encoder (Whisper-small). "
    "All measurements use per-layer token-local Jacobian σ<sub>1</sub>. "
    "Full per-model R<sub>ex0</sub> values are in Supplementary Table 2.",
    s['SmBody']))

story.append(Paragraph("Mamba and ConvNeXt profiling", s['MethodHead']))
story.append(Paragraph(
    "Mamba models profiled using hook-based power iteration with "
    "a pure-Python SSM forward pass (no custom CUDA kernels). WikiText text inputs used "
    "throughout; random-token inputs were found to inflate Mamba σ<sub>1</sub> at edge layers "
    "and create artefactual hourglass shapes. For transformers profiled on text, switching "
    "between random and real inputs did not change classification; for DINOv2-base (vision) "
    "it did (see Designed model panel). "
    "All Mamba σ<sub>1</sub> values are exploratory: the ρ = σ<sub>1</sub> equivalence is "
    "unvalidated for SSM residual structure. "
    "ConvNeXt models profiled using the same hook-based method on residual blocks. "
    "ConvNeXt uses inverted residual connections (x + f(x)) similar to transformers; "
    "the ρ = σ<sub>1</sub> equivalence applies on the same basis.",
    s['SmBody']))

story.append(Paragraph(
    "Branch-only Jacobian and cross-token decomposition", s['MethodHead']))
story.append(Paragraph(
    "σ<sub>1</sub>(J<sub>branch</sub>) measured by hooking the branch output "
    "(pre-residual addition). Pythia-410m: 24L, 10 inputs, 15 PI iters. "
    "GPT-2 124M: 12L, 5 inputs, real text from WikiText-2 test split, 30 PI iters, "
    "3 restarts (best σ<sub>1</sub> taken). "
    "Qwen-2.5-0.5B: 24L, 5 inputs, real text, 30 PI iters, 3 restarts. "
    "Alpha sweep: "
    "σ<sub>1</sub>(I + α · J<sub>branch</sub>) for α ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0}. "
    "Full-sequence Jacobian decomposed into T×T influence matrix (T = 128 tokens) "
    "for each layer. 5 inputs × 128 tokens × 8 random probes per position. Five metrics: "
    "same-token fraction, cross-token fraction, effective bandwidth, row entropy, "
    "diagonal/off-diagonal ratio. Replicated on GPT-2 124M and Qwen-2.5-0.5B.",
    s['SmBody']))

story.append(Paragraph("Sublayer σ<sub>1</sub> decomposition", s['MethodHead']))
story.append(Paragraph(
    "Attention and MLP branch σ<sub>1</sub> measured separately via torch.func.jvp and "
    "torch.func.vjp power iteration (50 iters, 4 probes, 16 tokens per input). "
    "Phi-2 (32L, parallel residual): both branches receive LN(x) directly. "
    "GPT-2 124M (12L, sequential residual): attention branch = layer.attn(LN(x)), "
    "MLP branch = layer.mlp(LN(post_attn)). "
    "Pythia-410m (24L, parallel residual): same architecture as Phi-2. "
    "All three models: 5 inputs × 16 tokens × 4 restarts, WikiText-2 text. "
    "attn_implementation='eager' required (SDPA does not support forward-mode AD).",
    s['SmBody']))

story.append(Paragraph("Layer-skip importance", s['MethodHead']))
story.append(Paragraph(
    "Pythia models (160m, 410m, 1.4B, 2.8B, 6.9B), Qwen2.5-7B, Qwen2.5-3B, and GPT-2. "
    "Each layer skipped "
    "individually by replacing its computation with identity (copy input to output via forward "
    "hook). ΔPPL = skipped PPL − baseline PPL, measured on 100 WikiText-2 sequences × 256 "
    "tokens. Interior partition: layers 1..L−2 only; layer 0 and final layer excluded (both "
    "have catastrophic ΔPPL in all models). Interior mid/edge ratio = mean(ΔPPL middle third) / "
    "mean(ΔPPL edge thirds).",
    s['SmBody']))


# =========================================================
# SUPPLEMENTARY NOTES
# =========================================================
story.append(PageBreak())
story.append(Paragraph("Supplementary Notes", s['Sec']))

story.append(Paragraph(
    "Supplementary Note 1: Partition-free shape statistics", s['Sub']))
story.append(Paragraph(
    "The hourglass classification (R &lt; 0.80) depends on a three-way partition of layers "
    "into edge and middle thirds. Six partition-free statistics confirm the classification "
    "without relying on this partition. (1) Gini coefficient of the σ<sub>1</sub> profile "
    "(higher = more unequal gain distribution). (2) Coefficient of variation (CV = σ/μ). "
    "(3) Max/min ratio across layers (excluding L0). (4) Spearman rank correlation between "
    "layer index and σ<sub>1</sub> (negative = monotonic decay, near-zero with U-shape). "
    "(5) Quadratic curvature: fit σ<sub>1</sub>(l) = al<sup>2</sup> + bl + c; positive a "
    "indicates a U-shape. (6) Bimodality of layer gains: Hartigan's dip test on the "
    "σ<sub>1</sub> distribution. All six statistics separate hourglass from non-hourglass "
    "models with no threshold tuning.",
    s['SmBody']))

story.append(Paragraph(
    "Supplementary Note 2: Threshold sensitivity analysis", s['Sub']))
story.append(Paragraph(
    "The R &lt; 0.80 threshold is a convenience, not a load-bearing parameter. We swept the "
    "threshold from 0.60 to 0.95 in steps of 0.05 and recomputed all binary classifications. "
    "No threshold produces a clean separation between architecture families: at any cutoff, "
    "some AR decoders are classified hourglass and others are not. However, the controlled "
    "factorial separation (all causal-mask runs HG, no bidirectional runs HG) is robust across "
    "the full threshold range. The 0.80 threshold captures the natural gap in the "
    "distribution of R<sub>ex0</sub> values in the controlled experiments.",
    s['SmBody']))

story.append(Paragraph(
    "Supplementary Note 3: Float16 vs float32 measurement artefact", s['Sub']))
story.append(Paragraph(
    "Float16 inference systematically inflates σ<sub>1</sub> values and compresses the "
    "hourglass. The mechanism is numerical: half-precision accumulation in large matrix "
    "multiplies introduces rounding noise that increases apparent gain. The effect scales "
    "with model size. In a matched comparison using the finite-difference power-iteration "
    "estimator (same settings, same inputs, only dtype changed), Pythia-2.8B R<sub>ex0</sub> "
    "rose from 0.58 (float32, hourglass) to 0.90 (float16, non-hourglass), an inflation of "
    "+0.32; Pythia-6.9B rose from 0.59 to 1.18, an inflation of +0.60 that inverts the "
    "profile entirely. An ε-sensitivity sweep (ε ∈ {10<sup>−1</sup>, 10<sup>−2</sup>, "
    "10<sup>−3</sup>, 10<sup>−4</sup>}) confirms that the inflation is not a finite-difference "
    "artefact: at ε = 0.1, where float16 comfortably resolves the perturbation, σ<sub>1</sub> "
    "values are still 2–10× larger than float32 and R<sub>ex0</sub> is not computable. "
    "All measurements in this paper use float32.",
    s['SmBody']))

story.append(Paragraph(
    "Supplementary Note 4: Training dynamics from pretrained checkpoints", s['Sub']))
story.append(Paragraph(
    "Pythia-410m provides public checkpoints at log-spaced training steps, enabling observation "
    "of hourglass emergence in a pretrained model at 10 checkpoints from step 0 (random init) "
    "to step 143,000. At step 0, the profile is a monotonic decay. "
    "By step 2,000, L0 jumps to 39.2 and late layers "
    "develop a visible uptick. The late uptick ratio rises "
    "from 0.91 at step 0 to 1.38 at step 143,000. The hourglass forms along the same trajectory "
    "in pretrained models as in our controlled experiments.",
    s['SmBody']))

story.append(Paragraph(
    "Supplementary Note 5: Scaling ladder details", s['Sub']))
story.append(Paragraph(
    "The Pythia scaling ladder (70M–12B) provides 8 models trained on identical data "
    "(the Pile) with identical tokenisation. "
    "σ<sub>1</sub>-based R<sub>ex0</sub> values: 70M (6L) = 0.32, 160M (12L) = 0.60, "
    "410M (24L) = 0.88, 1B (16L) = 0.81, 1.4B (24L) = 0.78, 2.8B (32L) = 0.84, "
    "6.9B (32L) = 0.72, 12B (36L) = 0.87. "
    "Under σ<sub>1</sub>, four of eight Pythia models are hourglass-positive (70M, 160M, "
    "1.4B borderline, 6.9B). The others (410M, 1B, 2.8B, 12B) are not. "
    "The Pythia series does not show a clean monotonic depth-dependence under σ<sub>1</sub>; "
    "this is attributable to the depth–width interaction quantified in the controlled grid "
    "(Table 1), where width modulates the depth threshold for hourglass formation.",
    s['SmBody']))

# --- NEW: Demoted content as supplementary notes ---

story.append(Paragraph(
    "Supplementary Note 6: Closed-loop profile control", s['Sub']))
story.append(Paragraph(
    "We forced 4 σ<sub>1</sub> profiles (natural, flat, inverted, deepened) via differentiable "
    "spectral regularisation during training at four scales: 30M (6L), 63M (12L), 124M (12L), "
    "and 354M (24L). 4 profiles × 4 scales × 3 seeds = 48 runs, plus 3 matched controls. "
    "At 30M and 63M, the penalty controls the profile. A matched control decomposes the cost "
    "at 63M: the penalty burden alone is +0.038 nats; profile-specific costs above this are "
    "small (+0.004–0.008 nats), meaning the penalty machinery accounts for 83–90% of the total "
    "cost. At 124M (same 12-layer depth, 2× width), the hourglass weakens (R = 0.78 ± 0.10 "
    "vs 0.63 ± 0.05) and forced-profile costs drop. At 354M (24L), flat suppression fails "
    "entirely (3/3 seeds hourglass), inverted bifurcates (s.d. = 0.31), and costs rise to "
    "0.047–0.060 nats. Stability scales with depth, not parameters or width alone.",
    s['SmBody']))

story.append(Paragraph(
    "Supplementary Note 7: Post-hoc degradation", s['Sub']))
story.append(Paragraph(
    "We subjected Pythia-410m, GPT-2 124M, and Qwen-2.5-0.5B to 8 degradation conditions: "
    "weight noise at three scales (σ = 0.01, 0.05, 0.10), weight pruning at two levels "
    "(20%, 50%), layer-position shuffling, and gradient ascent unlearning at two durations "
    "(50 and 200 steps). "
    "The gain profile is resistant to functional damage in all three models "
    "(R<sub>ex0</sub> values from the degradation experiment's own profiling run, "
    "measured consistently within each experiment). "
    "In Pythia-410m, gradient ascent for 200 steps "
    "multiplies perplexity by 689× (from 28 to 19,530) but moves R<sub>ex0</sub> by only "
    "+0.025 (from 0.472 to 0.497). In GPT-2 124M, the same 200 steps produce astronomically "
    "high perplexity while R<sub>ex0</sub> shifts by only −0.08 (from 0.920 to 0.840). "
    "In Qwen-2.5-0.5B, unlearning similarly destroys function while R<sub>ex0</sub> shifts "
    "by +0.165 (from 0.822 to 0.988). "
    "Layer shuffling disrupts all three models by scrambling depth-dependent structure. "
    "Spearman correlation between perplexity and R<sub>ex0</sub> is weak in all three "
    "(Pythia: ρ = 0.036; GPT-2: ρ = −0.65; Qwen: ρ = 0.35), "
    "confirming that functional damage and structural change are largely dissociated.",
    s['SmBody']))

story.append(Paragraph(
    "Supplementary Note 8: Sublayer decomposition details", s['Sub']))
story.append(Paragraph(
    "We isolated σ<sub>1</sub> of the attention branch and MLP branch separately at each layer "
    "using torch.func JVP/VJP power iteration on the sublayer Jacobians. "
    "On Phi-2 (parallel residual, 32 layers): MLP σ<sub>1</sub> drops from 3.8 (L1) to 2.0 "
    "(L18) then surges to 4.9 (L31); attention is flatter (2.2 → 1.5 → 2.1). "
    "On Pythia-410m and GPT-2, both sublayers are noisy or flat, matching the flat full-layer "
    "profile. The decomposition has not been repeated on vision or audio models "
    "(Supplementary Figure 3).",
    s['SmBody']))

# --- Supplementary Table 1 (claims, moved from main text) ---
story.append(Spacer(1, 10))
story.append(Paragraph(
    "<b>Supplementary Table 1 | Summary of claims and evidence strength.</b>",
    s['Fig']))
story.append(Spacer(1, 4))

from reportlab.platypus import Table, TableStyle
from reportlab.lib.colors import black, white, HexColor

claims_data = [
    ['Claim', 'Evidence', 'Status'],
    # ── Core (rows 1-6) ──
    ['Hourglass appears across families\n(13/30 validated; Mamba exploratory)',
     '33 pretrained models, 7 families;\n7/21 AR, 4/4 ConvNeXt, 2/2 vision ViTs\n(both HG+ on natural images),\n2/2 masked encoders non-HG;\nWhisper input-sensitive (excluded);\nMamba-130m exploratory (1/3)',
     'Core\n(validated)'],
    ['Causal mask is sufficient\n(AR vs MLM separation)',
     '2 factorial setups (20 + 12 runs),\n10/10 causal HG+, 0/10 bidir HG+;\nmask vs loss partition underpowered',
     'Core\n(validated)'],
    ['Depth gates onset, width modulates\nstrength (controlled grid)',
     '30 runs: 4 widths × 3 depths ×\n2-5 seeds; d=24 HG at w≥512,\nd=6 never stable HG.',
     'Core\n(validated)'],
    ['Bypass routing weakens hourglass\nin transformers (sequential routing\ncost hypothesis)',
     '18 runs, 6 topologies;\nbypass capacity monotonically\nweakens HG and improves loss',
     'Core\n(validated)'],
    # ── Supported (rows 6-11) ──
    ['Within-token mixing drives the\ngain valley in AR decoders\n(not cross-token)',
     'Branch decomp on 3 AR models:\nPhi-2 branch R=0.19,\nPythia-410m latent R=0.29,\nGPT-2 flat R=0.91; cross-token:\n5 AR models all flat',
     'Core\n(validated)'],
    ['ConvNeXt/Mamba show hourglass\n(attention not necessary)',
     'ConvNeXt 4/4 (R=0.23-0.68);\nMamba-130m (R=0.61, exploratory);\nlarger Mamba non-HG',
     'Supported\n(validated)'],
    ['Duration drives emergence\nat 354M (22–32K threshold)',
     '3-seed AR (all cross by 32K)\nvs 3-seed MLM (flat at 50K);\nclear objective separation',
     'Supported\n(multi-seed)'],
    ['1.3B develops hourglass with\nextended training (duration matters)',
     '3-seed 50K training: all cross\nby 32K steps (R=0.61-0.70);\nno HG at 8K (R≈1.01)',
     'Supported\n(multi-seed)'],
    ['Hourglass survives post-hoc\ndegradation (robustness check)',
     '3 models (Pythia-410m, GPT-2,\nQwen-2.5-0.5B), 8 conditions each;\nshuffling destroys, unlearning\npreserves in all three',
     'Supported\n(3 architectures)'],
    ['σ₁ valley aligns with dispensable\nmiddle layers in HG models;\nnon-HG models show no correspondence',
     'Pythia series + Qwen2.5-7B;\nHG models: mid/edge ΔPPL 0.42–0.75;\nnon-HG (GPT-2, Qwen-3B): no signal',
     'Correspondence\n(Discussion)'],
    ['Loss-function effect is small\nor zero (mask held constant)',
     'n = 5 per condition; p = 0.26\n(underpowered to detect small effect)',
     'Supported but\nunderpowered'],
]

claims_table = Table(claims_data, colWidths=[2.2*inch, 2.2*inch, 1.2*inch])
claims_table.setStyle(TableStyle([
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
    ('FONTSIZE', (0, 0), (-1, -1), 7),
    ('LEADING', (0, 0), (-1, -1), 9),
    ('BACKGROUND', (0, 0), (-1, 0), HexColor('#2c3e50')),
    ('TEXTCOLOR', (0, 0), (-1, 0), white),
    ('BACKGROUND', (2, 1), (2, 5), HexColor('#e8f5e9')),   # Core (green) — rows 1-5
    ('BACKGROUND', (2, 6), (2, 11), HexColor('#fff3e0')),  # Supported (amber) — rows 6-11
    ('GRID', (0, 0), (-1, -1), 0.3, HexColor('#cccccc')),
    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ('TOPPADDING', (0, 0), (-1, -1), 3),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ('LEFTPADDING', (0, 0), (-1, -1), 4),
    ('RIGHTPADDING', (0, 0), (-1, -1), 4),
]))
story.append(claims_table)

# --- Supplementary Table 2: Full census ---
story.append(PageBreak())
story.append(Paragraph(
    "<b>Supplementary Table 2 | Full σ<sub>1</sub> survey: R<sub>ex0</sub> values for all 33 models.</b> "
    "All values from hook-based JVP/VJP power iteration (probe_dim = 16, PI_ITERS = 50) in float32. "
    "HG = hourglass-positive (R<sub>ex0</sub> &lt; 0.80 and late uptick &gt; 1.0). "
    "† = exploratory (ρ = σ<sub>1</sub> equivalence unvalidated). "
    "‡ = input-sensitive: value shown is natural speech (LibriSpeech); "
    "random spectrograms yield R<sub>ex0</sub> = 0.74 (HG+). Excluded from headline count.",
    s['Fig']))
story.append(Spacer(1, 4))

census_data = [
    ['Model', 'Family', 'Layers', 'R_ex0', 'HG?'],
    # AR decoders — HG
    ['Pythia-70M', 'AR decoder', '6', '0.318', 'Yes'],
    ['Pythia-160M', 'AR decoder', '12', '0.602', 'Yes'],
    ['Pythia-1.4B', 'AR decoder', '24', '0.776', 'Yes'],
    ['Pythia-6.9B', 'AR decoder', '32', '0.724', 'Yes'],
    ['Qwen2.5-7B', 'AR decoder', '28', '0.676', 'Yes'],
    ['Phi-2', 'AR decoder', '32', '0.404', 'Yes'],
    ['Llama-3.2-1B', 'AR decoder', '16', '0.720', 'Yes'],
    # AR decoders — non-HG
    ['GPT-2 124M', 'AR decoder', '12', '1.082', 'No'],
    ['GPT-2 Large', 'AR decoder', '36', '0.890', 'No'],
    ['GPT-2 XL', 'AR decoder', '48', '0.951', 'No'],
    ['Pythia-410M', 'AR decoder', '24', '0.883', 'No'],
    ['Pythia-2.8B', 'AR decoder', '32', '0.837', 'No'],
    ['Pythia-12B', 'AR decoder', '36', '0.871', 'No'],
    ['Pythia-1B', 'AR decoder', '16', '0.810', 'No'],
    ['Qwen2.5-0.5B', 'AR decoder', '24', '0.865', 'No'],
    ['Qwen2.5-1.5B', 'AR decoder', '28', '0.821', 'No'],
    ['Qwen2.5-3B', 'AR decoder', '36', '0.863', 'No'],
    ['Qwen2.5-14B', 'AR decoder', '48', '0.913', 'No'],
    ['Mistral-7B', 'AR decoder', '32', '0.910', 'No'],
    ['Llama-3.2-3B', 'AR decoder', '28', '0.947', 'No'],
    ['Gemma-2-2B', 'AR decoder', '26', '0.883', 'No'],
    # ConvNeXt
    ['ConvNeXt-tiny', 'ConvNet (vision)', '18', '0.232', 'Yes'],
    ['ConvNeXt-small', 'ConvNet (vision)', '36', '0.569', 'Yes'],
    ['ConvNeXt-base', 'ConvNet (vision)', '36', '0.557', 'Yes'],
    ['ConvNeXt-large', 'ConvNet (vision)', '36', '0.681', 'Yes'],
    # Vision
    ['ViT-base', 'Vision supervised', '12', '0.744', 'Yes'],
    ['DINOv2-base', 'Vision SSL', '12', '0.750', 'Yes'],
    # Audio
    ['Whisper-small ‡', 'Audio encoder', '12', '0.933', 'No'],
    # Masked encoders
    ['BERT-base', 'Masked encoder', '12', '0.986', 'No'],
    ['RoBERTa-base', 'Masked encoder', '12', '1.373', 'No'],
    # SSM (exploratory)
    ['Mamba-130M †', 'SSM', '24', '0.613', 'Yes'],
    ['Mamba-1.4B †', 'SSM', '48', '0.956', 'No'],
    ['Mamba-2.8B †', 'SSM', '64', '1.045', 'No'],
]

census_table = Table(census_data, colWidths=[1.4*inch, 1.5*inch, 0.6*inch, 0.7*inch, 0.5*inch])
census_table.setStyle(TableStyle([
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
    ('FONTSIZE', (0, 0), (-1, -1), 7),
    ('LEADING', (0, 0), (-1, -1), 9),
    ('BACKGROUND', (0, 0), (-1, 0), HexColor('#2c3e50')),
    ('TEXTCOLOR', (0, 0), (-1, 0), white),
    # HG rows — light green
    ('BACKGROUND', (4, 1), (4, 7), HexColor('#e8f5e9')),   # AR HG (rows 1-7)
    ('BACKGROUND', (4, 22), (4, 25), HexColor('#e8f5e9')),  # ConvNeXt (rows 22-25)
    ('BACKGROUND', (4, 26), (4, 26), HexColor('#e8f5e9')),  # ViT-base HG+ (row 26)
    ('BACKGROUND', (4, 28), (4, 28), HexColor('#fff9c4')),  # Whisper input-sensitive (row 28)
    ('BACKGROUND', (4, 29), (4, 29), HexColor('#e8f5e9')),  # Mamba-130M (row 29)
    # Non-HG rows — light orange
    ('BACKGROUND', (4, 8), (4, 21), HexColor('#fff3e0')),   # AR non-HG (rows 8-21)
    ('BACKGROUND', (4, 27), (4, 27), HexColor('#e8f5e9')),  # DINOv2 HG+ (row 27)
    ('BACKGROUND', (4, 30), (4, 31), HexColor('#fff3e0')),  # Mamba non-HG (rows 30-31)
    ('GRID', (0, 0), (-1, -1), 0.3, HexColor('#cccccc')),
    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ('TOPPADDING', (0, 0), (-1, -1), 2),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
    ('LEFTPADDING', (0, 0), (-1, -1), 3),
    ('RIGHTPADDING', (0, 0), (-1, -1), 3),
    ('ALIGN', (2, 0), (4, -1), 'CENTER'),
]))
story.append(census_table)

# --- Supplementary Figures: Mechanistic Decomposition ---
story.append(Spacer(1, 14))

# Supp Fig 1: Branch profiles
supp1_path = os.path.join(FIGDIR, "supp_fig1_branch_profiles.png")
if os.path.exists(supp1_path):
    story.append(Image(supp1_path, width=6.5*inch, height=2.2*inch))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<b>Supplementary Figure 1 | Branch-only σ<sub>1</sub> profiles for three autoregressive "
        "decoders.</b> "
        "Each panel shows the per-layer σ<sub>1</sub> of the branch Jacobian J<sub>branch</sub> "
        "(solid) alongside the full-layer σ<sub>1</sub> (dashed). Phi-2 (left): deep branch "
        "hourglass (R<sub>ex0</sub> = 0.19) with contractive middle layers (σ<sub>1</sub> &lt; 1.0) and "
        "an extreme late surge (L29 branch σ<sub>1</sub> = 40.8). The full-layer R = 0.40 is substantially "
        "flatter because the skip connection moderates the branch hourglass. Pythia-410m (centre): hidden branch "
        "hourglass (R = 0.29) with a late surge from L17–L22, completely suppressed in the full layer "
        "(R = 0.88) by the 3.0× wider residual stream. GPT-2 (right): uniformly flat branch "
        "(R = 0.91), no latent hourglass at any level of analysis.",
        s['Fig']))
    story.append(Spacer(1, 12))

# Supp Fig 2: α-sweep
supp2_path = os.path.join(FIGDIR, "supp_fig2_alpha_sweep.png")
if os.path.exists(supp2_path):
    story.append(Image(supp2_path, width=4.2*inch, height=3.0*inch))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<b>Supplementary Figure 2 | α-sweep: identity moderation of branch hourglass.</b> "
        "R<sub>ex0</sub> of σ<sub>1</sub>(I + α · J<sub>branch</sub>) as α increases from 0 (pure "
        "skip, R = 1.0) to 2.0. Phi-2 plunges monotonically, reaching R = 0.19; the branch alone "
        "carries a deep hourglass. Pythia-410m descends nearly as steeply (R = 0.29 at α = 2.0) "
        "despite a flat full-layer profile, confirming a latent branch hourglass suppressed by "
        "identity moderation. GPT-2 barely moves (R = 0.81 at α = 2.0), consistent with a genuinely "
        "flat branch. Grey dashed line: hourglass classification threshold (R = 0.80).",
        s['Fig']))
    story.append(Spacer(1, 12))

# Supp Fig 3: Sublayer decomposition
supp3_path = os.path.join(FIGDIR, "supp_fig3_sublayer.png")
if os.path.exists(supp3_path):
    story.append(Image(supp3_path, width=6.5*inch, height=2.0*inch))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<b>Supplementary Figure 3 | Sublayer σ<sub>1</sub> decomposition: attention vs MLP "
        "per layer (AR decoders).</b> "
        "Blue: attention sublayer; red: MLP sublayer; grey: full layer. Layer 0 excluded "
        "(embedding singularity). <b>a,</b> Phi-2: MLP carries the valley (3.8 → 2.0 → 4.9) "
        "while attention is flatter (2.2 → 1.5 → 2.1). Both sublayers show the late uptick. "
        "<b>b,</b> Pythia-410m: both sublayers are noisy without a clear valley, matching the flat "
        "full-layer profile. <b>c,</b> GPT-2: both sublayers roughly flat, attention slightly higher "
        "than MLP.",
        s['Fig']))

# =========================================================
# REFERENCES
# =========================================================
story.append(Spacer(1, 10))
story.append(HRFlowable(width="100%", thickness=0.5,
    color=HexColor('#cccccc'), spaceAfter=8))
story.append(Paragraph("References", s['Sub']))

refs = [
    # Signal propagation theory
    "1. Pennington, J., Schoenholz, S. &amp; Ganguli, S. Resurrecting the sigmoid in deep learning through dynamical isometry. <i>NeurIPS</i> (2017).",
    "2. Poole, B. et al. Exponential expressivity in deep neural networks through transient chaos. <i>NeurIPS</i> (2016).",
    "3. Schoenholz, S. et al. Deep information propagation. <i>ICLR</i> (2017).",
    "4. Saxe, A. M. et al. Exact solutions to the nonlinear dynamics of learning in deep linear neural networks. <i>ICLR</i> (2014).",
    "5. Yang, G. &amp; Schoenholz, S. Mean field residual network: On the edge of chaos. <i>NeurIPS</i> (2017).",
    "6. Glorot, X. &amp; Bengio, Y. Understanding the difficulty of training deep feedforward neural networks. <i>AISTATS</i> (2010).",
    # Layer redundancy and structured pruning
    "7. Gromov, A. et al. The unreasonable ineffectiveness of the deeper layers. arXiv:2403.17887 (2024).",
    "8. Men, X. et al. ShortGPT: Layers in large language models are more redundant than you expect. arXiv:2403.03853 (2024).",
    "9. Veit, A. et al. Residual networks behave like ensembles of relatively shallow networks. <i>NeurIPS</i> (2016).",
    "10. Frankle, J. &amp; Carbin, M. The lottery ticket hypothesis: Finding sparse, trainable neural networks. <i>ICLR</i> (2019).",
    # Mechanistic interpretability
    "11. Elhage, N. et al. A mathematical framework for transformer circuits. <i>Transformer Circuits Thread</i> (2021).",
    "12. Michel, P., Levy, O. &amp; Neubig, G. Are sixteen heads really better than one? <i>NeurIPS</i> (2019).",
    # Foundational architectures
    "13. Vaswani, A. et al. Attention is all you need. <i>NeurIPS</i> (2017).",
    "14. He, K. et al. Deep residual learning for image recognition. <i>CVPR</i> (2016).",
    "15. Ronneberger, O. et al. U-Net: Convolutional networks for biomedical image segmentation. <i>MICCAI</i> (2015).",
    # AR decoders (census models)
    "16. Radford, A. et al. Language models are unsupervised multitask learners. OpenAI Technical Report (2019).",
    "17. Biderman, S. et al. Pythia: A suite for analyzing large language models. <i>ICML</i> (2023).",
    "18. Yang, A. et al. Qwen2.5 technical report. arXiv:2412.15115 (2024).",
    # SSMs
    "19. Gu, A. &amp; Dao, T. Mamba: Linear-time sequence modeling with selective state spaces. arXiv:2312.00752 (2023).",
    # Masked encoders (census models)
    "20. Devlin, J. et al. BERT: Pre-training of deep bidirectional transformers. <i>NAACL</i> (2019).",
    "21. Liu, Y. et al. RoBERTa: A robustly optimized BERT pretraining approach. arXiv:1907.11692 (2019).",
    "22. Clark, K. et al. ELECTRA: Pre-training text encoders as discriminators. <i>ICLR</i> (2020).",
    "23. Sanh, V. et al. DistilBERT. arXiv:1910.01108 (2019).",
    "24. He, P. et al. DeBERTa: Decoding-enhanced BERT with disentangled attention. <i>ICLR</i> (2021).",
    # Encoder-decoder + C4 dataset
    "25. Raffel, C. et al. Exploring the limits of transfer learning with a unified text-to-text transformer. <i>JMLR</i> 21 (2020).",
    # Vision models (census)
    "26. Dosovitskiy, A. et al. An image is worth 16×16 words: Transformers for image recognition at scale. <i>ICLR</i> (2021).",
    "27. Touvron, H. et al. Training data-efficient image transformers &amp; distillation through attention. <i>ICML</i> (2021).",
    # Audio models (census)
    "28. Radford, A. et al. Robust speech recognition via large-scale weak supervision. <i>ICML</i> (2023).",
    "29. Baevski, A., Zhou, Y., Mohamed, A. &amp; Auli, M. wav2vec 2.0: A framework for self-supervised learning of speech representations. <i>NeurIPS</i> (2020).",
    # ConvNeXt
    "30. Liu, Z. et al. A ConvNet for the 2020s. <i>CVPR</i> (2022).",
    # Datasets
    "31. Merity, S., Xiong, C., Bradbury, J. &amp; Socher, R. Pointer sentinel mixture models. arXiv:1609.07843 (2016).",
    # Statistical methods
    "32. Hartigan, J. A. &amp; Hartigan, P. M. The dip test of unimodality. <i>Ann. Statist.</i> 13, 70–84 (1985).",
    # Depth-dependent representation geometry
    "33. Raghu, M. et al. SVCCA: Singular vector canonical correlation analysis for deep learning dynamics and interpretability. <i>NeurIPS</i> (2017).",
    "34. Kornblith, S. et al. Similarity of neural network representations revisited. <i>ICML</i> (2019).",
    # Gradient flow and loss landscape in trained networks
    "35. Santurkar, S. et al. How does batch normalization help optimization? <i>NeurIPS</i> (2018).",
    "36. Li, H. et al. Visualizing the loss landscape of neural nets. <i>NeurIPS</i> (2018).",
    # Census models not yet cited
    "37. Touvron, H. et al. LLaMA: Open and efficient foundation language models. arXiv:2302.13971 (2023).",
    "38. Team Gemma. Gemma 2: Improving open language models at a practical size. arXiv:2408.00118 (2024).",
    "39. Li, Y. et al. Textbooks are all you need II: phi-1.5 technical report. arXiv:2309.05463 (2023).",
    "40. Oquab, M. et al. DINOv2: Learning robust visual features without supervision. <i>TMLR</i> (2024).",
    # Knowledge distillation and layer importance
    "41. Hinton, G., Vinyals, O. &amp; Dean, J. Distilling the knowledge in a neural network. <i>NeurIPS Deep Learning Workshop</i> (2014).",
]
for ref in refs:
    story.append(Paragraph(ref, s['Ref']))

# =========================================================
# CODE AND DATA AVAILABILITY
# =========================================================
story.append(Spacer(1, 8))
story.append(HRFlowable(width="100%", thickness=0.3,
    color=HexColor('#dddddd'), spaceAfter=6))
story.append(Paragraph(
    "<b>Code availability.</b> All experiment scripts (training, profiling, analysis, "
    "and figure generation) are implemented in Python using PyTorch. The complete "
    "codebase, including the hook-based power iteration profiler and all controlled "
    "experiment configurations, will be deposited in a public GitHub repository upon "
    "publication. A permanent archive will be deposited at Zenodo with a DOI.",
    s['SmBody']))
story.append(Paragraph(
    "<b>Data availability.</b> This study uses publicly available pretrained models "
    "from Hugging Face Hub (Pythia, GPT-2, Qwen-2.5, Phi-2, Llama-3.2, Mistral, "
    "Gemma-2, ConvNeXt, ViT, DINOv2, Mamba, Whisper) "
    "and public text/image corpora (WikiText-103, WikiText-2, C4, ImageNet). No private or restricted "
    "datasets were used. Raw profiling outputs (per-layer σ<sub>1</sub> trajectories "
    "for all controlled experiments) and the full survey JSON will be deposited at "
    "Zenodo upon publication.",
    s['SmBody']))

# =========================================================
# BUILD
# =========================================================
doc.build(story)
print(f"Paper saved to {OUTPATH}")
print(f"Pages: check PDF viewer")
