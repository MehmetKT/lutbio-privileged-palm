# Privileged contact palmprint for contactless multimodal verification (LUTBIO)

YZM5110 practical project. Contact-based palmprint is used **only during training** as privileged information
to improve a contactless verification system (contactless palm, face, voice, periocular, ear) that never
sees a contact scanner at deployment.

> Status: baseline stage. Distillation, fusion and robustness experiments are added in later commits.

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
* EER and TAR at FAR = 1% and 0.1%; 95% CI of the EER by resampling subjects (500 bootstrap draws).
* Images are resized whole to 224×224 (no palm ROI crop yet).

## Results so far (test subjects, frozen DINOv2 ViT-B/14)

| Comparison | Subjects | EER % (95% CI) | TAR@FAR=1% | TAR@FAR=0.1% |
|---|---|---|---|---|
| contact-contact | 56 | 7.0 (3.6–10.9) | 88.7 | 83.9 |
| contactless-contactless | 56 | 13.1 (7.7–18.5) | 80.4 | 73.2 |
| contact(gallery)-contactless(probe) | 56 | 42.1 (38.7–46.0) | 1.6 | 0.4 |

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
