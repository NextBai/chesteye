"""Central paths and constants for the VinBigData CXR pipeline.

All paths are resolved relative to the repo root so the package works
regardless of the current working directory. The raw Kaggle dataset is
treated as read-only; all generated artifacts land under ``data/``.
"""
from __future__ import annotations

from pathlib import Path

# --- repo layout -----------------------------------------------------------
ROOT: Path = Path(__file__).resolve().parents[1]
DATA_SRC: Path = ROOT / "vinbigdata-chest-xray-abnormalities-detection"

TRAIN_CSV: Path = DATA_SRC / "train.csv"
SAMPLE_SUBMISSION: Path = DATA_SRC / "sample_submission.csv"
TRAIN_DCM_DIR: Path = DATA_SRC / "train"
TEST_DCM_DIR: Path = DATA_SRC / "test"

# generated artifacts (gitignored)
OUT: Path = ROOT / "data"
PNG_DIR: Path = OUT / "processed" / "png"          # {split}/{image_id}.png
META_DIR: Path = OUT / "processed" / "meta"        # fused labels + image meta
FEAT_DIR: Path = OUT / "features"                  # {split}/{image_id}.npy

# --- labels ----------------------------------------------------------------
NUM_CLASSES: int = 14  # class_id 0..13 are real abnormalities
NO_FINDING_ID: int = 14
CLASS_NAMES: tuple[str, ...] = (
    "Aortic enlargement",      # 0
    "Atelectasis",             # 1
    "Calcification",           # 2
    "Cardiomegaly",            # 3
    "Consolidation",           # 4
    "ILD",                     # 5
    "Infiltration",            # 6
    "Lung Opacity",            # 7
    "Nodule/Mass",             # 8
    "Other lesion",            # 9
    "Pleural effusion",        # 10
    "Pleural thickening",      # 11
    "Pneumothorax",            # 12
    "Pulmonary fibrosis",      # 13
    "No finding",              # 14
)

# --- normalization ---------------------------------------------------------
CLIP_LOW_PCT: float = 1.0
CLIP_HIGH_PCT: float = 99.0
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID: tuple[int, int] = (8, 8)

# --- RAD-DINO --------------------------------------------------------------
RADDINO_MODEL: str = "microsoft/rad-dino"
RADDINO_FEAT_DIM: int = 768        # hidden_size
RADDINO_PATCH_GRID: int = 37       # image_size 518 / patch 14
RADDINO_NUM_PATCHES: int = RADDINO_PATCH_GRID * RADDINO_PATCH_GRID  # 1369
RADDINO_SEQ_LEN: int = RADDINO_NUM_PATCHES + 1                      # +CLS = 1370
# image transform (verified 2026-06-24 from AutoImageProcessor, not memory):
# resize shortest_edge=518 (BICUBIC), center-crop 518x518, rescale /255,
# normalize mean/std=[0.5307, 0.2583] across all 3 channels.
RADDINO_INPUT_SIZE: int = 518
RADDINO_MEAN: float = 0.5307
RADDINO_STD: float = 0.2583

# --- reproducibility -------------------------------------------------------
SEED: int = 0          # stage1 / rerank / probes / train
# Deliberate divergence: yolo_export.py carries its own SEED = 42 because the
# published 80/20 stratified split (and every LB number downstream of it) was
# produced with 42. Changing either value silently re-splits the data, so the
# contract test tests/test_contract_constants.py pins both.

# --- WBF -------------------------------------------------------------------
WBF_IOU_THR: float = 0.55
WBF_SKIP_BOX_THR: float = 0.0

SPLITS: tuple[str, ...] = ("train", "test")


def png_path(split: str, image_id: str) -> Path:
    return PNG_DIR / split / f"{image_id}.png"


def feat_path(split: str, image_id: str) -> Path:
    return FEAT_DIR / split / f"{image_id}.npy"


def dicom_path(split: str, image_id: str) -> Path:
    d = TRAIN_DCM_DIR if split == "train" else TEST_DCM_DIR
    return d / f"{image_id}.dicom"
