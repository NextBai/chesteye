# VinBigData Chest X-ray Abnormality Detection — Three-Model Cascade and a 7-way WBF Ensemble

[![CI](https://github.com/NextBai/vinbigdata-cxr-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/NextBai/vinbigdata-cxr-detection/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Model](https://img.shields.io/badge/🤗-model-yellow)](https://huggingface.co/LawrenceBai/vinbigdata-cxr-yolo26l)
[![Results board](https://img.shields.io/badge/HF%20Space-results__board-orange)](https://huggingface.co/spaces/LawrenceBai/vinbigdata-results)

> A **detection-only** medical imaging pipeline (box + class + confidence): on the Kaggle
> *VinBigData Chest X-ray Abnormalities Detection* competition, heterogeneous ensembling
> inside a **single detector architecture** lifted mAP@IoU>0.4 from 0.222 to
> **0.274 private / 0.253 public**.

> **Zero-install preview**: the score chain, per-class measurements, the submission checksum
> and the list of refuted experiments live on a bilingual static results board hosted on
> Hugging Face's free **Static** Space (a Gradio or Docker Space needs PRO even for the free
> CPU quota, which is why the board is a dependency-free static page):
> <https://huggingface.co/spaces/LawrenceBai/vinbigdata-results>.
> Weights: <https://huggingface.co/LawrenceBai/vinbigdata-cxr-yolo26l>.
> `NextBai` is the GitHub account and `LawrenceBai` the Hugging Face account — same person.

[繁體中文](README.md) | [English](README.en.md)

```
private 0.274 / public 0.253   ← the submission file ships in this repo; verify it yourself
single-detector baseline 0.222  ← net ensemble gain +0.052 (+23%)
1st place 0.314                 ← needs a heterogeneous detector ensemble; blocked by the 3-model constraint (gap −0.040)
```

---

## What this project does

Given a chest X-ray, output which abnormalities are present, where they are, and how
confident the model is. Scoring uses PASCAL VOC 2010 all-points **mAP @ IoU > 0.4**,
classes 0–13 only; class 14 ("No finding") has no ground-truth box, so those 1,999
images must emit a placeholder row.

Three layers, with strictly separated responsibilities:

| Layer | Model | Only ever does | Never does |
|---|---|---|---|
| Gate | RAD-DINO (frozen features + linear classifier) | decide whether an image has any abnormality | produce boxes |
| Detect | YOLO26l (CNN) | produce box, class, confidence | — |
| Refine | SAM3 | (deferred; not part of the FINAL chain) | — |

The FINAL submission is a **Weighted Box Fusion of seven heterogeneous YOLO26l
sub-models**. Heterogeneity comes from three orthogonal axes:

```
training subset (full / R11–R17 rare annotators / class 0&2 specialist)
   × checkpoint lineage (best / last)
      × inference head (end2end vs NMS + TTA)
```

## How the score accumulated

| stage | configuration | private | public |
|---|---|---:|---:|
| 0 | recall95 gate, single detector | 0.222 | 0.209 |
| 1 | 3-way WBF, iou 0.25 | 0.244 | 0.233 |
| 2 | + conf 0.05→0.005 | 0.251 | 0.236 |
| 3 | + base-last (epoch heterogeneity) | 0.262 | 0.245 |
| 4 | + base-TTA (multi-view) | 0.267 | 0.249 |
| 5 | + base-last-TTA | 0.271 | 0.247 |
| **6** | **+ rare-TTA = FINAL** | **0.274** | **0.253** |

Full numbers, per-class measurements and counter-examples: [docs/results.md](docs/results.md).
**Experiments that went the wrong way are all kept on record**: [docs/negative-results.md](docs/negative-results.md).

## The single most important lesson

This project nearly shipped "0.247 public / 0.207 private" as its headline result.
That f1-gate chain beat the recall95 baseline by +0.038 on the public leaderboard while
**regressing** 0.015 on the private one:

```
per-hop public gain   +0.002 → +0.020 → +0.027
per-hop private gain  −0.024 → −0.020 → −0.015
pub/priv gap          0.006 → 0.040 (a 6.7× widening)
```

The public leaderboard covers only a small slice of the 3,000 test images; selecting on
it means treating noise as signal. Every document in this repo is anchored to the
**private leaderboard and an independent validation set** (`src/eval/val_drift.py`:
val mAP@0.4 ≈ 0.1993, which tracks private, not public).

## Quick start

```bash
git clone https://github.com/NextBai/vinbigdata-cxr-detection.git
cd vinbigdata-cxr-detection
python -m pip install -r requirements-test.txt   # CPU only — tests and gates
python -m pytest                                 # 104 passed, 11 skipped (skips need the local feature cache or torch, not a GPU)
python tools/repo_hygiene.py && python tools/zh_variant_scan.py
```

To re-run the real pipeline (needs a GPU and the competition data):

```bash
python scripts/fetch_data.py --guide      # acquisition order and licence reminders
python scripts/fetch_data.py --mkdirs
# place the Kaggle DICOMs as the guide describes, then follow the run order in docs/reproduction.md
```

You can verify the result without running any model: `docs/evidence/sub_wbf7_raretta_iou025.csv`
is the file that was uploaded (SHA256 `157c0c99…af2bda`, recorded in `data/MANIFEST.json`).
Upload it to Kaggle to reproduce 0.274 / 0.253. The weights live in the Hugging Face repo
[`LawrenceBai/vinbigdata-cxr-yolo26l`](https://huggingface.co/LawrenceBai/vinbigdata-cxr-yolo26l);
download commands and per-file SHA256 are in [models/README.md](models/README.md), and the
charts are on the results board at <https://huggingface.co/spaces/LawrenceBai/vinbigdata-results>.

## Documentation map

| file | contents |
|---|---|
| [docs/results.md](docs/results.md) | score chain, per-class box counts, measured properties of the shipped submission |
| [docs/architecture.md](docs/architecture.md) | cascade design, per-module responsibilities, why RAD-DINO never produces boxes |
| [docs/reproduction.md](docs/reproduction.md) | environment, run order, the exact seven sub-model commands, known traps |
| [docs/dataset-sources.md](docs/dataset-sources.md) | VinBigData / VinDr-CXR provenance, composition, licence text |
| [docs/negative-results.md](docs/negative-results.md) | refuted experiments, with numbers |
| [docs/INFER.md](docs/INFER.md) | single-image inference and the submission format contract |
| [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) | directory layout and module dependencies |
| [docs/LICENSE_AND_ATTRIBUTION.md](docs/LICENSE_AND_ATTRIBUTION.md) | AGPL-3.0, upstream licences, attribution and privacy policy |
| `docs/*.mmd` | three architecture blueprints (decisions and dead ends annotated) |

## Licence and attribution

- Code: **AGPL-3.0** (this detector is built on Ultralytics YOLO; see
  [docs/LICENSE_AND_ATTRIBUTION.md](docs/LICENSE_AND_ATTRIBUTION.md)).
- Images are **not included**: the VinBigData competition rules explicitly prohibit
  redistribution, so the repo ships only an acquisition guide and `data/MANIFEST.json`.
- Upstream models: RAD-DINO (MIT), DINOv2 (Apache-2.0), SAM3 (custom terms, gated).
- This is **one researcher's independent work**, with no team division of labour. How the
  dataset authors and the competition organiser are cited is in `docs/dataset-sources.md`;
  other participants are referred to by rank only, never by personal identifier.
- Medical notice: this is competition research and **must not** be used for clinical diagnosis.

## Related projects in this series

| project | topic | metric |
|---|---|---|
| [chest-xray-radlora](https://github.com/NextBai/chest-xray-radlora) | parameter-efficient fine-tuning of a CXR vision-language model | classification / reporting |
| [cxr-grounded-report](https://github.com/NextBai/cxr-grounded-report) | report generation conditioned on detection output | grounding |
| [pcb-defect-detection](https://github.com/NextBai/pcb-defect-detection) | PCB defect detection (small objects + class imbalance) | mAP |
| [seatrash-marine-debris](https://github.com/NextBai/seatrash-marine-debris) | marine debris detection (heterogeneous detector ensemble) | mAP@50 |
| vinbigdata-cxr-detection | this repo: medical detection, ceiling of a single-architecture ensemble | mAP@0.4 |
