"""Export fused boxes to YOLO format for YOLO26 fine-tune (Phase 1, Ablation B).

Cascades off existing WBF-fused labels (no re-derivation). Images are
*hardlinked* into data/yolo/images/{split}/ (zero extra disk — PNG train
alone is 150 GB) so ultralytics' img2label_paths rule (path segment
/images/ -> /labels/) resolves labels correctly.

Label format (YOLO): one row per box, space-separated
    class_id cx cy w h   (all normalized 0..1, class_id 0..13)

Only any-finding images train the detector (4394 imgs), matching the
Stage-2 contract. No-finding images are NOT used as YOLO background here
— Stage-1 classifier handles that filter at inference. Adding background
images later is a one-line filter change.

Usage:
    python -m src.detect.yolo_export            # default 80/20 stratified
    python -m src.detect.yolo_export --val 0.15 # custom val fraction
    python -m src.detect.yolo_export --rare     # R11-17 rare-annotator finetune set
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from .. import config

YOLO_ROOT: Path = config.OUT / "yolo"
# NOTE: kept at 42 (not config.SEED=0) to preserve the exact train/val split of
# the already-trained baseline yolo26l_imgsz1024-2. Changing it would make
# re-training reproduce a *different* split than the shipped weights. The rest
# of the pipeline (stage1/rerank/probe) uses config.SEED.
SEED: int = 42

# Rare radiologists R11-R17: draw LARGER boxes than dominant R8/R9/R10
# (median area 135k-458k px^2 vs 92k-125k). The hidden test set is
# rare-annotator-marked, so the train (R8-10 dominated) → test (R11-17)
# box-size drift is the leading hypothesis for the 0.20 ceiling. Only 248
# train images are rare-only-annotated (zero overlap with R8-10 boxes) —
# a short finetune on them shifts the predicted box-size distribution
# toward test (2nd/5th place: +0.020 pub / +0.051 priv).
RARE_RADS: frozenset[str] = frozenset(f"R{i}" for i in range(11, 18))


def _stratified_split(img_ids: np.ndarray, labels: np.ndarray, val_frac: float,
                      stratify: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Image-level split. Stratified by primary class, unless ``stratify=False``
    (used for the tiny R11-17 set where some classes have <2 members and
    StratifiedShuffleSplit refuses)."""
    if stratify:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=SEED)
        train_idx, val_idx = next(sss.split(img_ids, labels))
    else:
        from sklearn.model_selection import ShuffleSplit
        sss = ShuffleSplit(n_splits=1, test_size=val_frac, random_state=SEED)
        train_idx, val_idx = next(sss.split(img_ids))
    return img_ids[train_idx], img_ids[val_idx]


def _primary_class(fused: pd.DataFrame) -> pd.DataFrame:
    """One row per image = its lowest class_id (deterministic stratify key)."""
    return fused.sort_values(["image_id", "class_id"]).drop_duplicates("image_id")


def _write_yolo_dataset(fused: pd.DataFrame, val_frac: float, root: Path,
                        yaml_path: Path, seed: int = SEED,
                        stratify: bool = True) -> dict:
    """Shared YOLO writer: split + hardlink images + labels + yaml.

    fused columns: image_id, class_id, x_min, y_min, x_max, y_max, width, height
    (boxes in native px; width/height per image for normalization). Images are
    hardlinked from data/processed/png/train (zero extra disk). Returns a report
    dict; also writes data.yaml at ``yaml_path``. ``stratify=False`` for the
    tiny R11-17 set (random split — per-class stratification breaks <2/class).
    """
    img_dir = root / "images"
    lbl_dir = root / "labels"
    prim = _primary_class(fused)
    train_ids, val_ids = _stratified_split(
        prim["image_id"].to_numpy(), prim["class_id"].to_numpy(), val_frac,
        stratify=stratify,
    )
    split_of = {iid: "train" for iid in train_ids}
    split_of.update({iid: "val" for iid in val_ids})

    for s in ("train", "val"):
        (img_dir / s).mkdir(parents=True, exist_ok=True)
        (lbl_dir / s).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "boxes": {"train": 0, "val": 0}, "skipped": 0}
    for image_id, g in fused.groupby("image_id"):
        s = split_of.get(image_id)
        if s is None:
            counts["skipped"] += 1
            continue
        src = config.png_path("train", image_id)
        if not src.exists():
            counts["skipped"] += 1
            continue
        dst_img = img_dir / s / f"{image_id}.png"
        if not dst_img.exists():
            try:
                src.link_to(dst_img) if hasattr(src, "link_to") else _hardlink(src, dst_img)
            except FileExistsError:
                pass
        w = float(g["width"].iloc[0]); h = float(g["height"].iloc[0])
        lines = []
        for _, r in g.iterrows():
            cx = ((r.x_min + r.x_max) / 2.0) / w
            cy = ((r.y_min + r.y_max) / 2.0) / h
            bw = (r.x_max - r.x_min) / w
            bh = (r.y_max - r.y_min) / h
            if bw <= 0 or bh <= 0:
                continue
            lines.append(f"{int(r.class_id)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (lbl_dir / s / f"{image_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[s] += 1
        counts["boxes"][s] += len(lines)

    yaml_path.write_text(
        f"path: {root.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {config.NUM_CLASSES}\n"
        f"names: [{', '.join(repr(n) for n in config.CLASS_NAMES[:config.NUM_CLASSES])}]\n"
    )
    return {**counts, "val_frac": val_frac, "yaml": str(yaml_path), "seed": seed}


def export(val_frac: float = 0.2) -> dict:
    """Export WBF-fused boxes (all annotators) to data/yolo — the main detector set."""
    fused = pd.read_parquet(config.META_DIR / "fused_boxes.parquet")
    meta = pd.read_parquet(config.META_DIR / "image_meta.parquet")
    # any-finding train images only (split == "train" in image_meta)
    meta = meta[(meta["split"] == "train") & (meta["any_finding"])].copy()
    keep = set(meta["image_id"])
    fused = fused[fused["image_id"].isin(keep)]
    # attach per-image W,H for normalization
    fused = fused.merge(meta[["image_id", "width", "height"]], on="image_id")

    report = _write_yolo_dataset(fused, val_frac, YOLO_ROOT, YOLO_ROOT / "data.yaml")
    (config.META_DIR / "yolo_export_report.json").write_text(json.dumps(report, indent=2))
    return report


def export_rare(val_frac: float = 0.2, out_name: str = "yolo_rare",
                classes: tuple[int, ...] | None = None) -> dict:
    """Export R11-17 rare-annotator boxes to a separate YOLO dataset for finetune.

    Filters train.csv to rare radiologists, re-runs WBF (reuse
    ``annotations.fuse_image``) on the 3 rare rads per image, and writes
    data/yolo_rare/. Only 248 images are rare-only-annotated — this is a
    *distribution-shift finetune set*, not a from-scratch train set: load
    from the main best.pt and finetune short / low-LR (trust LB over CV).

    ``classes``: if given, keep only those class boxes (3rd-place specialist
    recipe — e.g. (0, 2) for Aortic+Calcification). Images with no kept box
    are dropped. nc stays 14 so class ids map unchanged at replace-time.
    """
    from ..data import annotations as A

    df = pd.read_csv(config.TRAIN_CSV)
    df = df[df["rad_id"].isin(RARE_RADS)]
    per_image = A.build_per_image(df)  # groups R11-17 boxes per image per rad

    meta = pd.read_parquet(config.META_DIR / "image_meta.parquet")
    wh = {str(r.image_id): (int(r.width), int(r.height)) for r in meta.itertuples()}

    rows: list[dict] = []
    for image_id, entry in per_image.items():
        hw = wh.get(str(image_id))
        if hw is None:
            continue
        w, h = hw
        fb, _fs, fl = A.fuse_image(entry, (h, w))  # WBF on rare rads only
        for (x1, y1, x2, y2), _s, c in zip(fb, _fs, fl):
            if classes is not None and int(c) not in classes:
                continue
            rows.append(dict(image_id=str(image_id), class_id=int(c),
                             x_min=float(x1), y_min=float(y1),
                             x_max=float(x2), y_max=float(y2),
                             width=w, height=h))
    fused = pd.DataFrame(rows, columns=["image_id", "class_id", "x_min", "y_min",
                                        "x_max", "y_max", "width", "height"])

    root = config.OUT / out_name
    report = _write_yolo_dataset(fused, val_frac, root, root / "data.yaml",
                                 stratify=False)
    report["rare_rads"] = sorted(RARE_RADS)
    if classes is not None:
        report["specialist_classes"] = list(classes)
    (config.META_DIR / f"yolo_export_{out_name}_report.json").write_text(
        json.dumps(report, indent=2))
    return report


def _hardlink(src: Path, dst: Path) -> None:
    import os
    os.link(str(src), str(dst))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--rare", action="store_true",
                    help="export R11-17 rare-annotator finetune set (data/yolo_rare)")
    ap.add_argument("--specialist", type=str, default=None,
                    help="comma-separated class ids for a 3rd-place specialist "
                         "(e.g. '0,2' Aortic+Calcification). Implies --rare.")
    args = ap.parse_args()
    if args.specialist or args.rare:
        classes = tuple(int(c) for c in args.specialist.split(",")) if args.specialist else None
        out_name = "yolo_specialist" if classes else "yolo_rare"
        r = export_rare(args.val, out_name=out_name, classes=classes)
        tag = f"SPECIALIST cls={classes}" if classes else "RARE"
        print(f"[yolo_export] {tag} train={r['train']} val={r['val']} "
              f"boxes_train={r['boxes']['train']} boxes_val={r['boxes']['val']} "
              f"skipped={r['skipped']} -> {r['yaml']}")
    else:
        r = export(args.val)
        print(f"[yolo_export] train={r['train']} val={r['val']} "
              f"boxes_train={r['boxes']['train']} boxes_val={r['boxes']['val']} "
              f"skipped={r['skipped']} -> {r['yaml']}")


if __name__ == "__main__":
    main()
