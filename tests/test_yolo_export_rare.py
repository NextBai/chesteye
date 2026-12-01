"""GPU-free tests for src/yolo_export.export_rare (R11-17 finetune set).

Run:  python -m pytest tests/test_yolo_export_rare.py -v

Asserts the rare-annotator set contains ONLY R11-17-annotated images (no
R8-10 box leakage), the train/val split is image-disjoint, labels are
normalized, images are hardlinks (zero extra disk), and re-runs are
idempotent. The 248-image scarcity is the expected baseline.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.detect.yolo_export import export_rare, RARE_RADS

RARE_ROOT: Path = config.OUT / "yolo_rare"


@pytest.fixture(scope="module")
def report() -> dict:
    if not any((config.PNG_DIR / "train").glob("*.png")):
        pytest.skip("train PNGs absent — run src.data.preprocess --split train")
    return export_rare(val_frac=0.2)


def _rare_only_image_ids() -> set[str]:
    """Images with >=1 R11-17 box AND zero R8-10 boxes (the finetune set)."""
    df = pd.read_csv(config.TRAIN_CSV)
    df = df[df["class_id"] != config.NO_FINDING_ID].dropna(
        subset=["x_min", "y_min", "x_max", "y_max"]
    )
    rare_imgs = set(df[df["rad_id"].isin(RARE_RADS)]["image_id"].astype(str))
    dom_imgs = set(df[df["rad_id"].isin({"R8", "R9", "R10"})]["image_id"].astype(str))
    return rare_imgs - dom_imgs


def test_rare_only_no_dom_leakage(report: dict) -> None:
    """Every exported image must be R11-17-only (zero overlap with R8-10)."""
    expected = _rare_only_image_ids()
    got = {p.stem for p in (RARE_ROOT / "images" / "train").glob("*.png")}
    got |= {p.stem for p in (RARE_ROOT / "images" / "val").glob("*.png")}
    assert got == expected, f"rare set drift: missing {expected-got}, extra {got-expected}"
    assert len(got) == 248, f"expected 248 rare-only images, got {len(got)}"


def test_split_disjoint(report: dict) -> None:
    train = {p.stem for p in (RARE_ROOT / "images" / "train").glob("*.png")}
    val = {p.stem for p in (RARE_ROOT / "images" / "val").glob("*.png")}
    assert train & val == set(), "train/val image leakage"
    assert report["train"] == len(train)
    assert report["val"] == len(val)
    assert report["train"] + report["val"] == 248


def test_label_format_normalized(report: dict) -> None:
    for s in ("train", "val"):
        for lbl in (RARE_ROOT / "labels" / s).glob("*.txt"):
            for line in lbl.read_text().splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                assert len(parts) == 5, f"{lbl.name}: expected 5 cols"
                c = int(parts[0])
                assert 0 <= c < config.NUM_CLASSES, f"{lbl.name}: bad class {c}"
                cx, cy, w, h = map(float, parts[1:])
                assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
                assert 0.0 < w <= 1.0 and 0.0 < h <= 1.0


def test_hardlink_zero_copy(report: dict) -> None:
    """Rare-set images are hardlinks to the source PNGs (no 150 GB duplication)."""
    train_imgs = list((RARE_ROOT / "images" / "train").glob("*.png"))
    if not train_imgs:
        pytest.skip("no train images")
    dst = train_imgs[0]
    src = config.png_path("train", dst.stem)
    assert src.exists()
    assert dst.stat().st_ino == src.stat().st_ino, "hardlink broken (would double disk)"


def test_data_yaml_valid(report: dict) -> None:
    import yaml
    y = yaml.safe_load((RARE_ROOT / "data.yaml").read_text())
    assert y["nc"] == config.NUM_CLASSES
    assert len(y["names"]) == config.NUM_CLASSES
    assert y["train"].endswith("images/train")
    assert y["val"].endswith("images/val")
    assert y["path"] == RARE_ROOT.as_posix()


def test_idempotent(report: dict) -> None:
    r2 = export_rare(val_frac=0.2)
    assert r2["train"] == report["train"]
    assert r2["val"] == report["val"]
    assert r2["boxes"]["train"] == report["boxes"]["train"]
