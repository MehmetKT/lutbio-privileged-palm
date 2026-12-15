# Enrol once, verify anywhere: privileged contact palmprint for contactless multimodal verification (LUTBIO)

YZM5110 practical project. Contact-scanner palmprints are used **only during training**. The deployed
system is fully contactless: contactless palm, face, periocular, ear, back of hand and voice.

## Main results (confirmatory splits 10–19, 56 unseen test people each)

| What | Baseline | This project | Evidence |
|---|---|---|---|
| Enrol on contact scanner, verify with phone photo (cross-sensor EER) | 35.6% (phone-only head, B0) | **19.9%** (contact + contactless pooled in training) | better in 10/10 splits, Wilcoxon p = 0.002 |
| Cross-sensor TAR @ FAR = 1% | 8.6% | **31.6%** | same runs |
| Phone-to-phone EER (cost of pooling) | 1.98% | 1.80% | non-inferior, 95% CI of difference (−0.59, 0.24) |
| Six-modality fusion vs best single modality (clean) | 0.19% | **0.00%** | 9/10 better, 1 tie, Holm p = 0.016 |
| Same, with the palm photo blurred / low-res / dark | 0.19% | **0.00%** | Holm p = 0.016 each |
| 30% of inputs missing: adapt fusion to present modalities vs fill gaps with a default score | 5.45% | **1.43%** | 10/10, Holm p = 0.010 |

What did **not** work (reported, seeds 0–9): privileged distillation from a contact-palm teacher (KD) did not
lower phone-to-phone EER (smallest Holm p = 0.22), and an extra cross-sensor contrastive loss did not beat
pooled training once the training budget was equalised.

## Data access

This repository contains **no LUTBIO data**: no images, audio, embeddings, file index or file lists
(LUTBIO file names carry age and sex). `data_index/` and `.cache/` are git-ignored.
LUTBIO (Yang et al., *Information Fusion* 118, 2025, doi:10.1016/j.inffus.2025.102945) is distributed by its
authors on request under a confidentiality agreement: https://data.mendeley.com/datasets/jszw485f8j .
After access is granted, set `DATA` to the folder that holds the subject folders `001/ … 306/`.
Modality folders used: `palm_touch` (training only), `plam_touchless` (sic), `face`, `periocular`, `ear`,
`opisthenar` (back of hand), `voice`.

## Setup

Tested with Python 3.10.12 on Linux (WSL2), one NVIDIA RTX A6000 (48 GB); CPU also works, slowly.

```bash
git clone https://github.com/MehmetKT/lutbio-privileged-palm && cd lutbio-privileged-palm
git checkout v1.0
pip install -r requirements.txt
pip install matplotlib==3.10.9     # only for scripts/make_figures.py
```

Pinned versions (`requirements.txt`): torch 2.14.1, torchvision 0.29.2, timm 1.0.32, transformers 5.20.2,
huggingface-hub 2.7.0, scikit-learn 1.7.2, numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, pillow 12.3.0,
librosa 0.11.0, soundfile 0.14.0.

External dependencies, downloaded from Hugging Face on first use (frozen, never fine-tuned):
* image encoder `vit_base_patch14_dinov2.lvd142m` (timm, DINOv2 ViT-B/14, input 224×224);
* voice encoder `microsoft/wavlm-base-plus-sv` (WavLM-Base-Plus x-vector).

## Quick check without data

```bash
python scripts/smoke_test.py      # < 1 min on CPU; no GPU, no downloads, no LUTBIO
```
Trains the project's `Head` + `CosFace` on synthetic two-domain embeddings and prints cross-domain EER
for phone-only vs pooled training (about 28% vs 19%) and a two-modality fusion (about 15% single vs
5% fused). It checks the installation, not the report's numbers.

## Reproduce everything

Run from the repository root. Seeds and settings below are the defaults saved in each result file
(`"args"`).

```bash
DATA=/path/to/LUTBIO/data

# 0. index the dataset (local only, git-ignored) and frozen-encoder baseline
python scripts/make_split.py --data $DATA --out data_index --seed 0
python scripts/baseline_frozen.py --data $DATA --index data_index/file_index.csv      # results/baseline_frozen.json

# 1. frozen embeddings: 1 clean + 9 augmented views per sample (cached in .cache/views, git-ignored)
python scripts/extract_views.py --data $DATA --modalities palm_touch plam_touchless face periocular ear opisthenar
python scripts/extract_degraded.py --data $DATA      # contactless palm: blur, low resolution, dark + noise
python scripts/extract_voice.py --data $DATA         # voice + degraded voice (noise 5 dB, telephone band)

# 2. exploration (seeds 0-9)
python scripts/train_palm_kd.py                      # first KD variants, seeds 0-4      -> results/palm_kd.json
python scripts/train_palm_kd_v2.py                   # pre-registered B0 / pooled / KD   -> results/palm_kd_v2.json, palm_kd_v2_long.csv
python scripts/analyse_kd_v2.py                      # Wilcoxon + Holm                    -> results/palm_kd_v2_stats.csv
python scripts/train_align.py --out results/align_explore_v2.json   # cross-sensor contrastive loss, equal budget

# 3. confirmation (seeds 10-19, never used before the protocol was fixed)
python scripts/train_palm_kd_v2.py --seeds 10 11 12 13 14 15 16 17 18 19 --train_sizes 200 \
       --out results/confirm_interop.json            # family C
python scripts/train_unimodal.py --seeds 10 11 12 13 14 15 16 17 18 19 \
       --modalities face periocular ear opisthenar plam_touchless voice   # -> results/unimodal.json, .cache/proj/
python scripts/fusion_eval.py                        # family F -> results/fusion.json, fusion_stats.csv
python scripts/fusion_extra.py                       # missing-rate sweep, leave-one-out, voice degradation -> results/fusion_extra.json
python scripts/failure_analysis.py                   # errors by age band -> results/failure_analysis.json
python scripts/benchmark.py                          # parameters, latency, memory -> results/benchmark.json

# 4. report figures and the numbers behind them
python scripts/make_figures.py                       # -> results/figure_data.json, figures/fig1..fig8*.png
```

`results/` already holds every output, so step 4 runs without the dataset.

## Demo (typical and degraded case)

```bash
python scripts/demo.py --seed 10 --person 0
```
Text only: no face, ear, eye, palm image or voice is shown, and people are labelled A and B, never by ID.
Needs the locally cached test embeddings (`.cache/proj/seed10/`, made in step 3). It prints each
modality's z-normalised score and the fused decision for a genuine attempt and an impostor attempt:
1. all six modalities, clean: genuine fused z = +6.26 → accept; impostor +0.31 → reject (threshold 4.75);
2. dark palm photo, face and voice missing: the palm score alone drops from +7.3 to +0.8 (it would reject
   on its own), yet the fused system still accepts the genuine user (+5.18) and rejects the impostor (−0.23).

A screen recording of this terminal output is the fallback if the dataset is not available.

## Protocol

* **Task:** verification. Embeddings are L2-normalised; scores are cosine similarities. Genuine = same
  person, impostor = different people. Metrics: EER, TAR at FAR = 1% and 0.1%.
* **Splits:** subject-disjoint, 200 train / 50 validation / 56 test people per split seed, drawn inside each
  training script from the seed. Smaller training sets (25, 50, 100) are nested subsets of the 200.
* **Model:** frozen encoder + small head (768 → 512 → 256, BatchNorm, ReLU, dropout 0.1) trained with
  CosFace (s = 30, m = 0.35); 60 epochs, Adam, lr 1e-3, weight decay 1e-4, batch 256; epoch chosen on
  validation EER. Augmentation: random resized crop (0.6–1), rotation ±10°, colour jitter; no flips.
* **Methods (palm):** B0 = contactless images only; pooled = contact and contactless images of the same
  people in one head; KD = B0 + feature and relational distillation from a contact-palm teacher (weight
  chosen on validation from {0.1, 0.3, 1}); align = pooled + cross-sensor supervised contrastive loss (τ = 0.1).
* **Cross-sensor:** contact images as gallery, contactless images as probes, all pairs.
* **Fusion:** attempt k = the k-th sample of each modality (3 attempts per person). Scores z-normalised
  with validation impostor statistics; logistic-regression weights (clipped ≥ 0) fitted on validation.
  Missing inputs: `lr` renormalises over present modalities, `lr_zero` fills them with 0, `mean` averages
  present z-scores.
* **Degradations** (never seen in training): palm blur σ = 3, low resolution 56 px, dark ×0.4 + noise 0.05;
  voice noise at 5 dB SNR, telephone band (8 kHz).
* **Statistics:** paired two-sided Wilcoxon signed-rank over 10 split seeds (smallest possible p = 0.002),
  Holm correction within each family, bootstrap CIs; results reported whatever their direction.

### Statistical protocol for exploration (fixed 2026-12-14, before `train_palm_kd_v2.py` was run)

* Primary: KD lowers contactless EER compared with B0. Secondary: KD compared with pooled.
* 4 training sizes × 4 test conditions (clean, blur, low-res, dark) = 16 tests per comparison; seeds 0–9;
  Holm within each family of 16.

### Confirmatory protocol (fixed 2026-12-14, before any run on seeds 10–19)

**Family C, sensor interoperability.** C1 (primary): pooled vs B0, cross-sensor EER. C2 (non-inferiority):
pooled vs B0, contactless EER; non-inferior if the upper bound of the 95% bootstrap CI (10 000 resamples
of seeds) of the mean paired difference is below 1.0 point.

**Family F, multimodal fusion** (Holm over its 5 tests). F1: `lr` fusion vs best single modality (chosen on
validation), clean. F2: the same with the contactless palm blurred, low-res, dark (3 tests). F3: random
missing inputs (p = 0.3 per modality per attempt), `lr` vs `lr_zero`.

## Detailed results

### Frozen-encoder baseline (seed 0 test split, no training)

| Comparison | EER % (95% CI) | TAR@FAR=1% | TAR@FAR=0.1% |
|---|---|---|---|
| contact–contact | 7.0 (3.0–10.7) | 88.7 | 83.9 |
| contactless–contactless | 13.1 (7.4–18.4) | 80.4 | 73.2 |
| contact gallery – contactless probe | 42.1 (38.3–45.9) | 1.6 | 0.4 |

CI: 500 bootstrap draws of test people; pairs between two draws of the same person are left out.

### Exploration (seeds 0–9, mean EER %, `results/palm_kd_v2_long.csv`)

| Training people | B0 cross | KD cross | pooled cross | B0 phone | KD phone | pooled phone |
|---|---|---|---|---|---|---|
| 25 | 37.3 | 33.3 | 27.8 | 4.12 | 3.73 | 4.24 |
| 50 | 37.0 | 29.3 | 25.4 | 3.02 | 3.16 | 2.54 |
| 100 | 36.1 | 25.5 | 21.9 | 2.24 | 2.47 | 2.17 |
| 200 | 35.6 | 22.1 | 19.9 | 2.01 | 2.31 | 2.23 |

KD vs B0, phone-to-phone: no test significant after Holm (smallest Holm p = 0.22); with 25 people KD was
better in 8/10 splits (uncorrected p = 0.027). Cross-sensor alignment loss: 21.4% vs 20.5% for pooled
(`results/align_explore_v2.json`).

### Confirmation (seeds 10–19)

**Family C** (`results/confirm_interop.json`): see the main table. C1: pooled better in 10/10 splits,
p = 0.002. C2: mean difference −0.18 points, 95% CI (−0.59, 0.24): non-inferior.

**Family F** (`results/fusion.json`, `results/fusion_stats.csv`)

| Test | A | B | EER % A | EER % B | A better | Holm p |
|---|---|---|---|---|---|---|
| F1 clean | lr fusion | best single | 0.00 | 0.19 | 9/10 (1 tie) | 0.016 |
| F2 palm blurred / low-res / dark | lr fusion | best single | 0.00 | 0.19 | 9/10 (1 tie) | 0.016 each |
| F3 missing (p = 0.3) | lr renormalised | lr zero-filled | 1.43 | 5.45 | 10/10 | 0.010 |

Single modalities, clean (attempt-level EER %): face 0.07, ear 0.66, back of hand 1.34, contactless palm
1.73, periocular 2.28, voice 3.43.

### Further analyses (exploratory, seeds 10–19, `results/fusion_extra.json`, `results/failure_analysis.json`)

* **Missing-rate sweep** (EER % at 0 / 10 / 20 / 30 / 40 / 50% missing): `lr_zero` 0 / 0.39 / 1.74 / 4.52 /
  8.05 / 15.58; `lr` 0 / 0.07 / 0.14 / 0.48 / 1.11 / 1.63; `mean` 0 / 0 / 0.10 / 0.34 / 0.86 / 1.19.
* **Leave one modality out** (30% missing, fused EER %): all six 0.32; without voice 0.46, periocular 0.48,
  face 0.58, contactless palm 0.64, ear 0.70, back of hand 0.77.
* **Without face:** fused 0.00 vs best remaining single modality (ear) 0.66.
* **Degradations:** palm alone 1.73 clean, 4.89 blur, 4.75 low-res, 9.60 dark; voice alone 3.43 clean,
  9.70 noise, 4.36 telephone; fused 0.00 in every case.
* **Age:** false rejections (%) for under 40 / 40–59 / 60+: ear 2.36 / 3.94 / 4.81, voice 1.05 / 5.35 / 2.68,
  periocular 0.94 / 3.65 / 2.42, contactless palm 2.89 / 1.72 / 1.66, back of hand 2.36 / 0.72 / 1.16,
  face 0 / 0.34 / 0.10. About 13 / 23 / 20 test people per band per split, so these rates are rough.
  The 6 hardest of 56 test people account for 82–100% of each modality's false rejections.

### Cost (`results/benchmark.json`)

| Component | Parameters | GPU (RTX A6000) | CPU |
|---|---|---|---|
| DINOv2 ViT-B/14 image encoder | 85.7 M | 13.7 ms / image | 180 ms / image |
| WavLM-Base-Plus voice encoder | 101.1 M | 35.1 ms / 4 s clip | 321 ms / 4 s clip |
| Trained head | 0.53 M (image), 0.40 M (voice) | 0.54 ms | 0.15 ms |

Peak GPU memory 776 MB; stored template 1 KB per modality.

### Caveats

* Face alone is near-perfect on LUTBIO (0.07%), so F1/F2 differences are small in absolute terms. An EER of
  0 means perfect separation of 56 test people, not a general error rate.
* Under missing inputs, single-modality EERs are computed only on pairs where that modality is present;
  fusion decides on every pair, so the two are not directly comparable.
* Mean-score fusion (not pre-registered) did better than `lr` under missing inputs (0.19% vs 1.43% at 30%).
* Attempt k uses each modality's k-th sample; for ear this compares the same ear side more often than the
  all-pairs unimodal protocol, so ear looks stronger in fusion than in `results/unimodal.json`.
* Images are resized whole to 224×224, with no palm region-of-interest crop.
* One dataset, one capture campaign; no cross-dataset test.

## Reproducibility limits

* Pretrained weights come from Hugging Face; if a hosted file changes, embeddings can change.
* GPU kernels can introduce small numerical differences between machines; all seeds are fixed in the code.
* LUTBIO itself is access-controlled, so steps 0–3 need the authors' permission. Step 4, the smoke test and
  every number in `results/` need no data.

## Layout

```
configs/    experiment settings
scripts/    one entry point per experiment, analysis, figure and demo
src/        metrics.py (EER, TAR, pair scores, bootstrap), embed.py (frozen encoders), heads.py (head, CosFace, KD and contrastive losses)
results/    saved metrics (JSON/CSV) behind every table and figure of the report
figures/    PNG figures made by scripts/make_figures.py
```

## References

* Yang et al. (2025). LUTBIO multimodal biometric database. *Information Fusion* 118, 102945.
  doi:10.1016/j.inffus.2025.102945
* Vapnik & Vashist (2009). Learning using privileged information. *Neural Networks* 22(5), 544–557.
  doi:10.1016/j.neunet.2009.06.042
* Chen et al. (2022). WavLM. *IEEE JSTSP* 16(6), 1505–1518. doi:10.1109/JSTSP.2022.3188113
* Jain, Nandakumar & Ross (2005). Score normalization in multimodal biometric systems. *Pattern
  Recognition* 38(12), 2270–2285. doi:10.1016/j.patcog.2005.01.012
