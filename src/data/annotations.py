"""Annotation reconciliation via Weighted Box Fusion (WBF).

The dataset is multi-annotator: each image is labeled by 3 of 17
radiologists, and ``class_id == 14`` (No finding) rows carry no box.
We treat each radiologist as one "model" in the WBF ensemble, drop
No-finding rows, and fuse the remaining boxes. The fused ``score``
reflects inter-rater agreement (1.0 = unanimous).

Outputs (parquet under ``data/processed/meta/``):
    fused_boxes.parquet  one row per fused box
        image_id, class_id, score, x_min, y_min, x_max, y_max  (native px)
    image_meta.parquet   one row per image
        image_id, split, width, height, any_finding, n_boxes
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from ensemble_boxes import weighted_boxes_fusion

from .. import config
from .dicom_io import read_dicom_shape


def build_per_image(df: pd.DataFrame) -> dict:
    """Group rows by image_id; each radiologist's boxes become a WBF entry.

    Public cross-package contract: consumed by yolo_export (rare/specialist export).
    """
    images: dict[str, dict] = {}
    for image_id, g in df.groupby("image_id"):
        per_rad_boxes: list[np.ndarray] = []
        per_rad_scores: list[np.ndarray] = []
        per_rad_labels: list[np.ndarray] = []
        for _rad, rg in g.groupby("rad_id"):
            box_rows = rg[rg["class_id"] != config.NO_FINDING_ID].dropna(
                subset=["x_min", "y_min", "x_max", "y_max"]
            )
            if len(box_rows) == 0:
                continue  # this rad saw no abnormality (or only No finding)
            boxes = box_rows[["x_min", "y_min", "x_max", "y_max"]].to_numpy(
                dtype=np.float64
            )
            labels = box_rows["class_id"].to_numpy(dtype=np.int64)
            per_rad_boxes.append(boxes)
            per_rad_scores.append(np.ones(len(boxes), dtype=np.float64))
            per_rad_labels.append(labels)
        images[image_id] = dict(
            boxes=per_rad_boxes, scores=per_rad_scores, labels=per_rad_labels
        )
    return images


def fuse_image(entry: dict, hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run WBF on one image's per-radiologist boxes.

    Returns fused (boxes_native [N,4], scores [N], labels [N]).
    Empty if no radiologist found any abnormality.
    """
    h, w = hw
    boxes_list, scores_list, labels_list = entry["boxes"], entry["scores"], entry["labels"]
    if not boxes_list:
        return (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )
    # normalize each annotator's boxes to [0,1]
    norm_boxes = [b / np.array([w, h, w, h], dtype=np.float64) for b in boxes_list]
    fb, fs, fl = weighted_boxes_fusion(
        norm_boxes,
        scores_list,
        labels_list,
        iou_thr=config.WBF_IOU_THR,
        skip_box_thr=config.WBF_SKIP_BOX_THR,
    )
    if len(fb) == 0:
        return (
            np.zeros((0, 4), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.int64),
        )
    native = np.asarray(fb, dtype=np.float64) * np.array([w, h, w, h], dtype=np.float64)
    return native, np.asarray(fs, dtype=np.float64), np.asarray(fl, dtype=np.int64)


def build_labels(csv_path: Path | None = None, out_dir: Path | None = None) -> None:
    csv_path = csv_path or config.TRAIN_CSV
    out_dir = out_dir or config.META_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    per_image = build_per_image(df)

    box_rows: list[dict] = []
    meta_rows: list[dict] = []
    for image_id, entry in per_image.items():
        try:
            h, w = read_dicom_shape(config.dicom_path("train", image_id))
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[annotations] skip {image_id}: {exc}")
            continue
        fb, fs, fl = fuse_image(entry, (h, w))
        any_finding = int(len(fb) > 0)
        for (x1, y1, x2, y2), s, c in zip(fb, fs, fl):
            box_rows.append(
                dict(
                    image_id=image_id,
                    class_id=int(c),
                    score=float(s),
                    x_min=float(x1),
                    y_min=float(y1),
                    x_max=float(x2),
                    y_max=float(y2),
                )
            )
        meta_rows.append(
            dict(
                image_id=image_id,
                split="train",
                width=int(w),
                height=int(h),
                any_finding=any_finding,
                n_boxes=int(len(fb)),
            )
        )

    fused_df = pd.DataFrame(
        box_rows,
        columns=["image_id", "class_id", "score", "x_min", "y_min", "x_max", "y_max"],
    )
    meta_df = pd.DataFrame(
        meta_rows,
        columns=["image_id", "split", "width", "height", "any_finding", "n_boxes"],
    )
    fused_path = out_dir / "fused_boxes.parquet"
    meta_path = out_dir / "image_meta.parquet"
    fused_df.to_parquet(fused_path, index=False)
    meta_df.to_parquet(meta_path, index=False)

    n_imgs = len(meta_df)
    n_pos = int(meta_df["any_finding"].sum())
    print(
        f"[annotations] {n_imgs} images | {n_pos} any-finding | "
        f"{len(fused_df)} fused boxes -> {fused_path.name}, {meta_path.name}"
    )


if __name__ == "__main__":
    build_labels()
