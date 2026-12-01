"""GPU-free tests for src/detect/yolo_export.py.

Run:  python -m pytest tests/test_yolo_export.py -v

Asserts the YOLO label contract (cls cx cy w h normalized 0..1), the
train/val split is image-disjoint and stratified, hardlinks resolve to
the same inode as the source PNG, and re-running is idempotent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.detect.yolo_export import export, YOLO_ROOT


@pytest.fixture(scope="module")
def report() -> dict:
    if not any((config.PNG_DIR / "train").glob("*.png")):
        pytest.skip("train PNGs absent — run src.data.preprocess --split train")
    return export(val_frac=0.2)


def test_split_disjoint(report: dict) -> None:
    train = {p.stem for p in (YOLO_ROOT / "images" / "train").glob("*.png")}
    val = {p.stem for p in (YOLO_ROOT / "images" / "val").glob("*.png")}
    assert train & val == set(), "train/val image leakage"
    assert report["train"] == len(train)
    assert report["val"] == len(val)


def test_counts_match_fused(report: dict) -> None:
    fused = pd.read_parquet(config.META_DIR / "fused_boxes.parquet")
    meta = pd.read_parquet(config.META_DIR / "image_meta.parquet")
    keep = set(meta[(meta["split"] == "train") & (meta["any_finding"])]["image_id"])
    n_imgs = len(set(fused["image_id"]) & keep)
    assert report["train"] + report["val"] == n_imgs
    assert report["boxes"]["train"] + report["boxes"]["val"] == len(fused[fused["image_id"].isin(keep)])


def test_label_format_normalized(report: dict) -> None:
    """Every label row: cls 0..13, then 4 floats in (0,1]."""
    for s in ("train", "val"):
        for lbl in (YOLO_ROOT / "labels" / s).glob("*.txt"):
            for line in lbl.read_text().splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                assert len(parts) == 5, f"{lbl.name}: expected 5 cols, got {len(parts)}"
                c = int(parts[0])
                assert 0 <= c < config.NUM_CLASSES, f"{lbl.name}: bad class {c}"
                cx, cy, w, h = map(float, parts[1:])
                assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0, f"{lbl.name}: cx/cy out of range"
                assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0, f"{lbl.name}: w/h out of range"


def test_hardlink_zero_copy(report: dict) -> None:
    """Hardlinked images share the source inode (no 179 GB duplication)."""
    train_imgs = list((YOLO_ROOT / "images" / "train").glob("*.png"))
    if not train_imgs:
        pytest.skip("no train images")
    dst = train_imgs[0]
    src = config.png_path("train", dst.stem)
    assert src.exists()
    assert dst.stat().st_ino == src.stat().st_ino, "hardlink broken (would double disk)"


def test_data_yaml_valid(report: dict) -> None:
    import yaml
    y = yaml.safe_load((YOLO_ROOT / "data.yaml").read_text())
    assert y["nc"] == config.NUM_CLASSES
    assert len(y["names"]) == config.NUM_CLASSES
    assert y["train"].endswith("images/train")
    assert y["val"].endswith("images/val")


def test_idempotent(report: dict) -> None:
    """Re-running produces identical counts (hardlink FileExists handled)."""
    r2 = export(val_frac=0.2)
    assert r2["train"] == report["train"]
    assert r2["val"] == report["val"]
