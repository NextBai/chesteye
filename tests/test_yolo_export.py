"""Clean-checkout tests for src/detect/yolo_export.py (the main detector set).

Run:  python -m pytest tests/test_yolo_export.py -v

These tests used to `skip` unless the Kaggle train PNGs and the derived
parquets were present locally, which meant CI never executed a single
assertion about the YOLO export contract. They now build their own
synthetic workspace (fake PNG bytes + fabricated fused/meta tables) under
pytest's tmp dir and monkeypatch `src.config` paths onto it, so they run
everywhere and **touch no licensed dataset** — nothing here reads
`data/processed/**`, and the fake PNGs are 1x1 files this module writes.

What the fixture is designed to make observable (each one is a real branch
of `_write_yolo_dataset`/`export`, not decoration):

* non-square images (900x1400 vs 1200x1000) so an `h`/`w` swap in the
  normalization cannot hide inside the 0..1 range check;
* 8 primary classes x 5 images, so a stratified 80/20 split must land
  exactly 4 train / 1 val per class — a silent de-stratification shows up;
* one image whose PNG is missing -> the `skipped` counter;
* one `any_finding=False` image and one `split="test"` image -> prove
  `export()`'s filter keeps them out;
* one zero-width box -> prove degenerate rows are dropped, not exported.

Usage against *real* data stays available as before (`python -m
src.detect.yolo_export`); it just is no longer the only way to exercise
this code.
"""
from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.detect import yolo_export as Y

# A genuine 1x1 PNG. Nothing in the export path decodes these files (they are
# only hardlinked), but writing real PNG bytes keeps the fixture honest about
# what ultralytics will later open.
_PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

PRIMARY_CLASSES = (0, 2, 3, 5, 7, 9, 11, 13)   # 8 classes, 5 images each
PER_CLASS = 5
VAL_FRAC = 0.2
N_EXPORT = len(PRIMARY_CLASSES) * PER_CLASS     # 40 images that should land in a split


def _img_id(i: int) -> str:
    return f"synth{i:03d}"


def _dims(i: int) -> tuple[int, int]:
    """Alternate portrait/landscape so x/y and w/h are never interchangeable."""
    return (1200, 1000) if i % 2 == 0 else (900, 1400)


def _make_workspace(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fabricate png/train/*.png + fused_boxes.parquet + image_meta.parquet.

    Returns (fused, meta) so the tests can derive expectations from the same
    table they wrote, instead of hard-coding numbers that would drift.
    """
    png_dir = root / "png" / "train"
    meta_dir = root / "meta"
    png_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)

    fused_rows: list[dict] = []
    meta_rows: list[dict] = []

    for i in range(N_EXPORT):
        iid = _img_id(i)
        w, h = _dims(i)
        (png_dir / f"{iid}.png").write_bytes(_PNG_1PX)
        primary = PRIMARY_CLASSES[i % len(PRIMARY_CLASSES)]
        # 1 primary box + (i % 3) secondary boxes; every coordinate inside the frame
        edges = [(0.10, 0.10, 0.40, 0.55), (0.55, 0.20, 0.95, 0.80), (0.05, 0.60, 0.30, 0.98)]
        for k in range(1 + (i % 3)):
            x1, y1, x2, y2 = edges[k]
            # secondary class stays ABOVE the primary one: the split stratifies on
            # each image's *lowest* class_id (yolo_export._primary_class), so a
            # lower extra box would silently change the stratification key.
            fused_rows.append(dict(
                image_id=iid,
                class_id=primary if k == 0 else min(primary + 1, config.NUM_CLASSES - 1),
                x_min=round(x1 * w, 1), y_min=round(y1 * h, 1),
                x_max=round(x2 * w, 1), y_max=round(y2 * h, 1),
            ))
        meta_rows.append(dict(image_id=iid, split="train", width=w, height=h,
                              any_finding=True, n_boxes=1 + (i % 3)))

    # degenerate zero-width box on one exported image -> must be dropped, not written
    dg_w, dg_h = _dims(3)
    fused_rows.append(dict(image_id=_img_id(3), class_id=6, x_min=100.0, y_min=100.0,
                           x_max=100.0, y_max=300.0))

    # PNG absent -> counted as skipped, absent from both splits
    fused_rows.append(dict(image_id="synth_missing_png", class_id=0, x_min=10.0,
                           y_min=10.0, x_max=200.0, y_max=200.0))
    meta_rows.append(dict(image_id="synth_missing_png", split="train", width=1200,
                          height=1000, any_finding=True, n_boxes=1))

    # any_finding False -> export() must filter it out even though a box exists
    fused_rows.append(dict(image_id="synth_no_finding", class_id=1, x_min=10.0,
                           y_min=10.0, x_max=200.0, y_max=200.0))
    meta_rows.append(dict(image_id="synth_no_finding", split="train", width=1200,
                          height=1000, any_finding=False, n_boxes=1))

    # split != train -> export() must filter it out
    fused_rows.append(dict(image_id="synth_is_test", class_id=2, x_min=10.0,
                           y_min=10.0, x_max=200.0, y_max=200.0))
    meta_rows.append(dict(image_id="synth_is_test", split="test", width=1200,
                          height=1000, any_finding=True, n_boxes=1))

    fused = pd.DataFrame(fused_rows)
    meta = pd.DataFrame(meta_rows)
    fused.to_parquet(meta_dir / "fused_boxes.parquet", index=False)
    meta.to_parquet(meta_dir / "image_meta.parquet", index=False)
    return fused, meta


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """Synthetic dataset + patched config paths; runs export() once for the module."""
    root = tmp_path_factory.mktemp("vinbig_yolo_ws")
    fused, meta = _make_workspace(root)

    mp = pytest.MonkeyPatch()
    mp.setattr(config, "PNG_DIR", root / "png")
    mp.setattr(config, "META_DIR", root / "meta")
    mp.setattr(config, "OUT", root / "out")
    mp.setattr(Y, "YOLO_ROOT", root / "out" / "yolo")
    report = Y.export(val_frac=VAL_FRAC)
    yield {"report": report, "root": Y.YOLO_ROOT, "fused": fused, "meta": meta}
    mp.undo()


def _expected_lines(fused: pd.DataFrame, meta: pd.DataFrame, image_id: str) -> set[tuple]:
    """Recompute the YOLO rows for one image independently of the writer."""
    g = fused[fused["image_id"] == image_id]
    m = meta[meta["image_id"] == image_id].iloc[0]
    out = set()
    for r in g.itertuples():
        bw = (r.x_max - r.x_min) / m.width
        bh = (r.y_max - r.y_min) / m.height
        if bw <= 0 or bh <= 0:
            continue  # the writer drops degenerate boxes
        out.add((int(r.class_id),
                 round(((r.x_min + r.x_max) / 2.0) / m.width, 6),
                 round(((r.y_min + r.y_max) / 2.0) / m.height, 6),
                 round(bw, 6), round(bh, 6)))
    return out


def _read_labels(root: Path, split: str) -> dict[str, set[tuple]]:
    parsed = {}
    for lbl in (root / "labels" / split).glob("*.txt"):
        rows = set()
        for line in lbl.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            rows.add((int(parts[0]), *tuple(float(p) for p in parts[1:])))
        parsed[lbl.stem] = rows
    return parsed


def test_split_disjoint_and_complete(workspace: dict) -> None:
    """Image-level split: no overlap, and every kept image with a PNG is placed."""
    root = workspace["root"]
    train = {p.stem for p in (root / "images" / "train").glob("*.png")}
    val = {p.stem for p in (root / "images" / "val").glob("*.png")}
    assert train & val == set(), "train/val image leakage"

    expected = {_img_id(i) for i in range(N_EXPORT)}
    assert train | val == expected, "kept images must all be placed in exactly one split"
    assert "synth_missing_png" not in train | val
    assert "synth_no_finding" not in train | val
    assert "synth_is_test" not in train | val

    report = workspace["report"]
    assert report["train"] == len(train)
    assert report["val"] == len(val)
    assert report["skipped"] == 1, "missing-PNG image should be counted as skipped"


def test_split_is_stratified_per_class(workspace: dict) -> None:
    """80/20 stratified on the primary (lowest) class: 4 train / 1 val per class."""
    root = workspace["root"]
    train = {p.stem for p in (root / "images" / "train").glob("*.png")}
    val = {p.stem for p in (root / "images" / "val").glob("*.png")}
    for j, cls in enumerate(PRIMARY_CLASSES):
        ids = {_img_id(i) for i in range(N_EXPORT) if i % len(PRIMARY_CLASSES) == j}
        assert len(ids) == PER_CLASS, "fixture drift: primary classes must be balanced"
        assert len(ids & val) == 1, f"class {cls}: 20% of 5 stratified images is exactly one val image"
        assert len(ids & train) == PER_CLASS - 1, f"class {cls}: the rest goes to train"


def test_counts_match_fused(workspace: dict) -> None:
    """Reported box counts = fused rows for kept images, minus degenerate boxes."""
    fused = workspace["fused"]
    meta = workspace["meta"]
    report = workspace["report"]
    keep = set(meta[(meta["split"] == "train") & (meta["any_finding"])]["image_id"])
    # a kept image whose PNG is missing contributes zero label rows (skipped path)
    with_png = {iid for iid in keep if config.png_path("train", iid).exists()}
    written = fused[fused["image_id"].isin(with_png)]
    n_degenerate = sum(1 for r in written.itertuples()
                       if r.x_max <= r.x_min or r.y_max <= r.y_min)
    assert n_degenerate == 1, "fixture should carry exactly one zero-width box"
    assert report["boxes"]["train"] + report["boxes"]["val"] == len(written) - n_degenerate
    assert report["train"] + report["val"] == len(with_png)

    # every written label file agrees with the recomputed rows for that image
    for s in ("train", "val"):
        parsed = _read_labels(workspace["root"], s)
        for iid, rows in parsed.items():
            assert rows == _expected_lines(fused, meta, iid), f"{iid}: label rows drift"


def test_label_format_normalized(workspace: dict) -> None:
    """Every label row: cls 0..13, then 4 floats in (0,1]; cx/cy inside the frame."""
    for s in ("train", "val"):
        files = list((workspace["root"] / "labels" / s).glob("*.txt"))
        assert files, f"no label files written for {s}"
        for lbl in files:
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


def test_hardlink_zero_copy(workspace: dict) -> None:
    """Exported images are hardlinks to the source PNG (no duplicated pixels)."""
    dst = next(iter(sorted((workspace["root"] / "images" / "train").glob("*.png"))))
    src = config.png_path("train", dst.stem)
    assert src.exists()
    assert dst.read_bytes() == src.read_bytes()
    assert dst.stat().st_ino == src.stat().st_ino, "hardlink broken (would double disk)"
    assert dst.stat().st_nlink >= 2, "link count says this is a copy, not a hardlink"


def test_data_yaml_valid(workspace: dict) -> None:
    import yaml
    y = yaml.safe_load((workspace["root"] / "data.yaml").read_text())
    assert y["nc"] == config.NUM_CLASSES
    assert len(y["names"]) == config.NUM_CLASSES
    assert y["names"][:2] == list(config.CLASS_NAMES[:2])
    assert y["train"].endswith("images/train")
    assert y["val"].endswith("images/val")
    assert y["path"] == workspace["root"].as_posix()


def test_idempotent(workspace: dict) -> None:
    """Re-running over an existing export yields identical counts and bytes."""
    before = {p.name: (p.read_bytes(), p.stat().st_ino)
              for p in (workspace["root"] / "images" / "train").glob("*.png")}
    r2 = Y.export(val_frac=VAL_FRAC)
    assert r2["train"] == workspace["report"]["train"]
    assert r2["val"] == workspace["report"]["val"]
    assert r2["boxes"] == workspace["report"]["boxes"]
    assert r2["skipped"] == workspace["report"]["skipped"]
    after = {p.name: (p.read_bytes(), p.stat().st_ino)
             for p in (workspace["root"] / "images" / "train").glob("*.png")}
    assert after == before, "re-export replaced or added image files"
