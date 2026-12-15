# Privileged contact palmprint for contactless multimodal verification (LUTBIO)

YZM5110 practical project. Contact-based palmprint is used **only during training** as privileged information
to improve a contactless verification system (contactless palm, face, voice, periocular, ear) that never
sees a contact scanner at deployment.

> Status: experiments complete (exploration seeds 0–9, confirmation seeds 10–19). Report and demo in progress.

## Data access

This repository contains **no LUTBIO data**, no embeddings and no file index (file names carry age and sex).
LUTBIO (Yang et al., *Information Fusion* 118, 2025, doi:10.1016/j.inffus.2025.102945) is distributed by its
authors on request under a confidentiality agreement: see https://data.mendeley.com/datasets/jszw485f8j .
After access is granted, point `--data` at the folder that holds the subject folders `001/ … 306/`.

## Setup

Tested with Python 3.10.12 on Linux (WSL2), one NVIDIA RTX A6000.

```bash
pip install -r requirements.txt
```

The frozen encoder `vit_base_patch14_dinov2.lvd142m` (timm) is downloaded from Hugging Face on first use.
Its weights are fixed by name, but the hosting service is external: see *Reproducibility limits*.

## Run

```bash
# 1. subject-disjoint split (seed 0): 200 train / 50 val / 56 test subjects
python scripts/make_split.py --data /path/to/LUTBIO/data --out data_index --seed 0
# 2. frozen-encoder palmprint verification baseline
python scripts/baseline_frozen.py --data /path/to/LUTBIO/data --index data_index/file_index.csv
```

Outputs: `results/baseline_frozen.json`.

## Protocol

* Verification, not closed-set classification: every pair of images is scored by cosine similarity of
  L2-normalised embeddings; genuine = same subject, impostor = different subjects.
* Within-sensor: all unordered pairs of distinct images. Cross-sensor: contact images as gallery,
  contactless images as probes, all pairs.
* EER and TAR at FAR = 1% and 0.1%; 95% CI of the EER by resampling subjects (500 bootstrap draws); pairs between two draws of the same subject are left out.
* Images are resized whole to 224×224 (no palm ROI crop yet).

## Results so far (test subjects, frozen DINOv2 ViT-B/14)

| Comparison | Subjects | EER % (95% CI) | TAR@FAR=1% | TAR@FAR=0.1% |
|---|---|---|---|---|
| contact-contact | 56 | 7.0 (3.0–10.7) | 88.7 | 83.9 |
| contactless-contactless | 56 | 13.1 (7.4–18.4) | 80.4 | 73.2 |
| contact(gallery)-contactless(probe) | 56 | 42.1 (38.3–45.9) | 1.6 | 0.4 |

## Small runnable example (no data needed)

```bash
python scripts/smoke_test.py      # < 1 min on CPU, no GPU, no downloads, no LUTBIO
```
Trains the project's `Head` + `CosFace` on synthetic two-domain embeddings and prints
cross-domain EER for phone-only vs pooled training (about 28% vs 19%) and a two-modality
fusion (about 15% single vs 5% fused). It checks the installation, not the paper's numbers.

## Reproduce the report's figures

```bash
python scripts/make_figures.py    # reads results/*.json|csv, writes results/figure_data.json and figures/*.png
```
`results/figure_data.json` holds every number plotted in Figures 1–8 of the report.

## Demo (typical and degraded case)

```bash
python scripts/demo.py --seed 10 --person 0
```
Text-only: no face, ear, eye, palm image or voice is shown. Needs the locally cached
test embeddings (`.cache/proj/seed10/`, made by `scripts/train_unimodal.py`). It prints the
per-modality scores and the fused decision for a genuine and an impostor attempt,
(1) with all six modalities clean and (2) with a dark palm photo and face and voice missing.
In case 2 the palm score alone falls from +7.3 to +0.8 (below threshold), yet the fused
system still accepts the genuine user and rejects the impostor. A screen recording of
this terminal output is the fallback if the dataset is not available.

## Reproducibility limits

* Pretrained weights come from Hugging Face; if the hosted file changes, embeddings can change.
* GPU kernels can introduce small numerical differences between machines.

## Layout

```
configs/   experiment settings
scripts/   one entry point per experiment / report table
src/       metrics and model code
results/   saved metrics (JSON) used for the report
```


## Statistical protocol (fixed 2026-12-14, before `train_palm_kd_v2.py` was run)

* **Primary hypothesis:** privileged distillation (KD) lowers contactless EER compared with the
  contactless-only head (B0).
* **Secondary:** KD compared with pooled training on contact + contactless images.
* **Conditions:** 4 training-set sizes (25, 50, 100, 200 subjects) × 4 test conditions (clean, blur,
  low resolution, dark + noise; degradations never seen in training) = 16 tests per comparison.
* **Replication:** 10 subject-disjoint splits (seeds 0–9); validation (50) and test (56) subjects are
  fixed per seed; smaller training sets are nested subsets of the same 200-subject pool.
* **KD weight:** chosen per run on clean validation EER from {0.1, 0.3, 1.0}; test data never used for selection.
* **Test:** paired two-sided Wilcoxon signed-rank over the 10 seeds; Holm correction within each family of 16.
* Results are reported whatever their direction.

## Exploration outcome and confirmatory protocol (fixed 2026-12-14, before any run on seeds 10–19)

Seeds 0–9 were used for exploration. Findings there: privileged distillation did not lower contactless EER
(no test significant after Holm); an extra cross-sensor contrastive loss did not beat pooled training once
the training budget was equalised (`results/align_explore_v2.json`). Pooled training lowered the
cross-sensor EER (contact gallery, contactless probe) from about 36% to about 20% in 10/10 seeds.

Seeds 10–19 (subject splits never used before) are reserved for two confirmatory families:

**Family C — sensor interoperability** (`train_palm_kd_v2.py --seeds 10 … 19 --train_sizes 200`)
* C1 (primary): pooled vs B0, cross-sensor EER on test subjects; paired two-sided Wilcoxon over 10 seeds.
* C2 (non-inferiority): pooled vs B0, contactless EER; non-inferior if the upper bound of the 95%
  bootstrap CI (10 000 resamples of seeds) of the mean paired difference (pooled − B0) is below 1.0 point.

**Family F — multimodal fusion** (`train_unimodal.py` then `fusion_eval.py`, seeds 10–19)
deployment modalities: face, periocular, ear, opisthenar, contactless palm (pooled head), voice.
* F1 (primary): lr fusion vs best single modality (chosen on validation), clean test EER.
* F2: lr fusion vs best single modality with the contactless palm blurred, low-resolution, dark (3 tests).
* F3: under random missing modalities (p = 0.3 per modality per attempt), lr (renormalised) vs lr_zero.
* Paired two-sided Wilcoxon over 10 seeds; Holm correction over the 5 tests of family F.

All results are reported whatever their direction.


## Confirmatory results (seeds 10–19, 56 test subjects per split)

**Family C — sensor interoperability** (`results/confirm_interop.json`)

| | B0 (contactless-only head) | Pooled (contact images added in training) |
|---|---|---|
| Cross-sensor EER %, contact gallery → contactless probe | 35.6 ± 2.2 | **19.9 ± 1.9** |
| Cross-sensor TAR @ FAR = 1% | 8.6 | **31.6** |
| Contactless EER % | 1.98 | 1.80 |

* C1: pooled better in 10/10 splits, Wilcoxon p = 0.002.
* C2: mean contactless difference −0.18 points, 95% bootstrap CI (−0.59, 0.24): non-inferior (margin 1.0).

**Family F — multimodal fusion** (`results/fusion.json`, `results/fusion_stats.csv`)

| Test | A | B | mean EER % A | mean EER % B | A better | Holm p |
|---|---|---|---|---|---|---|
| F1 clean | lr fusion | best single (val-selected) | 0.00 | 0.19 | 9/10 (1 tie) | 0.016 |
| F2 palm blurred / low-res / dark | lr fusion | best single | 0.00 | 0.19 | 9/10 (1 tie) | 0.016 each |
| F3 random missing (p = 0.3) | lr renormalised | lr zero-imputed | 1.43 | 5.45 | 10/10 | 0.010 |

Caveats, stated with the results:
* Face alone is near-perfect on LUTBIO (attempt-level EER 0.07%); F1/F2 differences are therefore small in
  absolute terms and an EER of 0 means perfect separation of 56 test subjects, not a general error rate.
* In the missing scenario, single-modality EERs are computed only on attempt pairs where that modality is
  present (others give no decision); fusion decides on every pair, so the two are not directly comparable.
* Mean-score fusion (not pre-registered) did better than lr under missing modalities (0.19% vs 1.43%).
* Attempt k uses each modality's k-th sample; for ear this compares the same ear side more often than
  the all-pairs unimodal protocol, so ear looks stronger here than in `results/unimodal.json`.
* Exploratory negatives (seeds 0–9): privileged distillation and a cross-sensor contrastive loss did not
  beat pooled training.
