"""Reusability layer over cached RAD-DINO features.

Provides aligned access to (features, fused boxes, labels) so downstream
stages — Stage-1 any-finding gate, YOLO detector — consume the frozen
feature cache without recomputing the backbone.

Feature contract (verified 2026-06-24):
    data/features/{split}/{image_id}.npy  ->  (1369, 768) float16
    = RAD-DINO last_hidden_state[:, 1:, :] patch tokens (37x37 grid);
      the CLS token (index 0) was dropped at cache time.

Image-level embedding: mean over 1369 patches  -> (768,) float32.
Dense view:           reshape                  -> (37, 37, 768) float32.

The raw patch-token L2 norm does NOT localize lesions (measured 2026-06-24:
in-box energy ratio 0.879, top-5 high-energy patches 0% in box). This is a
DINO-family property — the discriminative signal lives in the 768-d vector
direction, not the norm. Downstream quality must therefore be measured via
linear probing, not norm saliency; see ``src.eval.probe_features``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config

PATCH_GRID: int = config.RADDINO_PATCH_GRID      # 37
FEAT_DIM: int = config.RADDINO_FEAT_DIM          # 768
NUM_PATCHES: int = config.RADDINO_NUM_PATCHES    # 1369


@dataclass(frozen=True)
class ImageFeatures:
    """One image's cached features aligned with its fused labels."""

    image_id: str
    feat: np.ndarray        # (num_patches, feat_dim) float16 — do not mutate
    boxes: np.ndarray       # (N,4) native px, float64; empty -> (0,4)
    class_ids: np.ndarray   # (N,) int64
    scores: np.ndarray      # (N,) float64 (WBF agreement, 0.333-1.0)
    width: int              # native px (0 for test split — no labels)
    height: int
    any_finding: int        # 1 if any fused box, else 0

    def pooled(self) -> np.ndarray:
        """Mean-pool patch tokens -> (feat_dim,) float32 (image-level embedding)."""
        return self.feat.astype(np.float32).mean(axis=0)

    def spatial(self) -> np.ndarray:
        """Reshape to (grid,grid,feat_dim) float32 for dense-prediction heads."""
        return self.feat.astype(np.float32).reshape(PATCH_GRID, PATCH_GRID, FEAT_DIM)

    def patch_in_box_mask(self) -> np.ndarray:
        """(grid,grid) bool: patches whose grid cell overlaps any fused box.

        Box coords are native px; we map to the grid by scaling. A cell
        is positive if any box covers it (rasterized on the grid, not by
        patch center, so small boxes still register at least one cell).
        """
        g = PATCH_GRID
        mask = np.zeros((g, g), dtype=bool)
        if self.boxes.size == 0 or self.width == 0 or self.height == 0:
            return mask
        for x1, y1, x2, y2 in self.boxes:
            gx1 = max(0, min(g, int(x1 / self.width * g)))
            gx2 = max(gx1 + 1, min(g, int(x2 / self.width * g)))
            gy1 = max(0, min(g, int(y1 / self.height * g)))
            gy2 = max(gy1 + 1, min(g, int(y2 / self.height * g)))
            mask[gy1:gy2, gx1:gx2] = True
        return mask


@lru_cache(maxsize=1)
def train_labels() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cached fused labels (boxes + meta). Read once per process.

    Public cross-package contract: consumed by stage1_classifier, probe_features.
    """
    boxes = pd.read_parquet(config.META_DIR / "fused_boxes.parquet")
    meta = pd.read_parquet(config.META_DIR / "image_meta.parquet")
    return boxes, meta


class FeatureStore:
    """Aligned accessor over the feature cache for one split.

    Labels are loaded lazily once (train only; test has no labels).
    """

    def __init__(self, split: str) -> None:
        if split not in config.SPLITS:
            raise ValueError(f"split must be one of {config.SPLITS}, got {split!r}")
        self.split = split

    @property
    def feat_dir(self) -> Path:
        return config.FEAT_DIR / self.split

    def ids(self, positive_only: bool = False) -> list[str]:
        """Image ids that have a feature cache (and optionally a finding)."""
        feat_ids = {p.stem for p in self.feat_dir.glob("*.npy")}
        if self.split != "train":
            return sorted(feat_ids)
        boxes, meta = train_labels()
        meta = meta[meta["split"] == self.split]
        if positive_only:
            meta = meta[meta["any_finding"] == 1]
        return sorted(set(meta["image_id"]) & feat_ids)

    def get(self, image_id: str) -> ImageFeatures:
        """Load one image's aligned features + labels."""
        feat_path = self.feat_dir / f"{image_id}.npy"
        if not feat_path.exists():
            raise FileNotFoundError(f"missing feature cache: {feat_path}")
        feat = np.load(feat_path)
        if feat.shape != (NUM_PATCHES, FEAT_DIM):
            raise ValueError(
                f"{image_id}: expected ({NUM_PATCHES},{FEAT_DIM}), got {feat.shape}"
            )
        if self.split != "train":
            return ImageFeatures(image_id, feat, np.zeros((0, 4), np.float64),
                                 np.zeros((0,), np.int64), np.zeros((0,), np.float64),
                                 0, 0, 0)
        boxes, meta = train_labels()
        mrow = meta[meta["image_id"] == image_id]
        if mrow.empty:
            raise KeyError(f"no image_meta row for {image_id}")
        mrow = mrow.iloc[0]
        brow = boxes[boxes["image_id"] == image_id]
        return ImageFeatures(
            image_id=image_id,
            feat=feat,
            boxes=brow[["x_min", "y_min", "x_max", "y_max"]].to_numpy(np.float64),
            class_ids=brow["class_id"].to_numpy(np.int64),
            scores=brow["score"].to_numpy(np.float64),
            width=int(mrow.width),
            height=int(mrow.height),
            any_finding=int(mrow.any_finding),
        )

    def pooled_matrix(self, image_ids: list[str]) -> np.ndarray:
        """Bulk mean-pool -> (N,feat_dim) float32."""
        out = np.empty((len(image_ids), FEAT_DIM), dtype=np.float32)
        for i, iid in enumerate(image_ids):
            out[i] = np.load(self.feat_dir / f"{iid}.npy").astype(
                np.float32, copy=False
            ).mean(axis=0)
        return out
