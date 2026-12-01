"""Weighted Box Fusion (WBF) ensemble of two YOLO submission CSVs (2026-07-02).

Last low-cost unverified path under the 3-model constraint: rare_finetune
(trained on R11-17 rare subset) + baseline (full set) are SAME architecture +
SAME imgsz but DIFFERENT training data => weak heterogeneity. An earlier run
refuted SAME-arch SAME-data WBF (-0.026 LB vs the single strongest model); this
tests whether training-data diversity
is enough heterogeneity to flip it. Bounded downside: WBF never adds boxes the
detectors didn't find, just re-weights/fuses them.

WBF (Solovyev et al. 2019): cluster boxes by IoU, output = weighted-avg coords
+ summed confidences. More accurate than NMS for ensembling diverse detectors.

Usage:
    python -m src.detect.wbf_ensemble --inputs sub_base_recall95.csv sub_rare_recall95.csv \
        --out sub_wbf_base_rare.csv --iou 0.55 --conf-skip 0.0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .prediction_string import NO_FINDING_ROW


def _parse(ps: str) -> list[tuple[int, float, float, float, float, float]]:
    """PredictionString -> list of (cls, conf, x1, y1, x2, y2). Empty if no-finding."""
    if ps == NO_FINDING_ROW or not ps.strip():
        return []
    toks = ps.split()
    return [(int(toks[i]), float(toks[i+1]), float(toks[i+2]), float(toks[i+3]),
             float(toks[i+4]), float(toks[i+5])) for i in range(0, len(toks), 6)]


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N,4) and (M,4) xyxy boxes."""
    xa, ya, x2a, y2a = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    xb, yb, x2b, y2b = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    inter = np.maximum(0.0, np.minimum(x2a[:, None], x2b[None, :]) - np.maximum(xa[:, None], xb[None, :])) * \
            np.maximum(0.0, np.minimum(y2a[:, None], y2b[None, :]) - np.maximum(ya[:, None], yb[None, :]))
    area_a = (x2a - xa) * (y2a - ya)
    area_b = (x2b - xb) * (y2b - yb)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def wbf_one_image(boxes_list, confs_list, cls_list, iou_thr: float = 0.55,
                  per_class_iou: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """WBF cluster + fuse boxes from N models for one image.

    per_class_iou: optional {cls_id: iou_thr} override; falls back to iou_thr.
    """
    all_boxes = np.concatenate(boxes_list) if boxes_list else np.zeros((0, 4))
    all_confs = np.concatenate(confs_list) if confs_list else np.zeros((0,))
    all_cls = np.concatenate(cls_list) if cls_list else np.zeros((0,), dtype=int)
    if len(all_boxes) == 0:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int)

    used = np.zeros(len(all_boxes), dtype=bool)
    fused_boxes, fused_confs, fused_cls = [], [], []
    for i in range(len(all_boxes)):
        if used[i]:
            continue
        cluster_idx = [i]
        used[i] = True
        thr_i = (per_class_iou or {}).get(int(all_cls[i]), iou_thr)
        for j in range(i + 1, len(all_boxes)):
            if used[j] or all_cls[j] != all_cls[i]:
                continue
            if _iou(all_boxes[i:i+1], all_boxes[j:j+1])[0, 0] >= thr_i:
                cluster_idx.append(j)
                used[j] = True
        cb = all_boxes[cluster_idx]
        cc = all_confs[cluster_idx]
        n = len(cluster_idx)
        w = cc / (cc.sum() + 1e-9)
        fused_boxes.append((cb * w[:, None]).sum(axis=0))
        fused_confs.append(cc.mean() * n / len(boxes_list))
        fused_cls.append(all_cls[i])
    return (np.array(fused_boxes) if fused_boxes else np.zeros((0, 4)),
            np.array(fused_confs) if fused_confs else np.zeros((0,)),
            np.array(fused_cls, dtype=int) if fused_cls else np.zeros((0,), dtype=int))


def ensemble(inp_paths: list[str], out_path: str, iou_thr: float = 0.55,
             conf_skip: float = 0.0, max_det: int = 50,
             per_class_iou: dict | None = None) -> Path:
    dfs = [pd.read_csv(p) for p in inp_paths]
    # align on image_id (all should be 3000 test images)
    image_ids = dfs[0]["image_id"].astype(str).tolist()
    for d in dfs:
        if list(d["image_id"].astype(str)) != image_ids:
            raise ValueError("image_id mismatch across inputs — ensure same test set")
    rows = []
    n_fused_finding = 0
    for iid in image_ids:
        boxes_list, confs_list, cls_list = [], [], []
        for d in dfs:
            dets = _parse(str(d.loc[d["image_id"].astype(str) == iid, "PredictionString"].iloc[0]))
            if dets:
                arr = np.array(dets, dtype=float)
                boxes_list.append(arr[:, 2:6])
                confs_list.append(arr[:, 1])
                cls_list.append(arr[:, 0].astype(int))
            else:
                boxes_list.append(np.zeros((0, 4)))
                confs_list.append(np.zeros((0,)))
                cls_list.append(np.zeros((0,), dtype=int))
        fb, fc, fcl = wbf_one_image(boxes_list, confs_list, cls_list, iou_thr, per_class_iou)
        keep = fc >= conf_skip
        fb, fc, fcl = fb[keep], fc[keep], fcl[keep]
        if len(fb) == 0:
            rows.append({"image_id": iid, "PredictionString": NO_FINDING_ROW})
            continue
        order = np.argsort(-fc)[:max_det]
        parts = [f"{int(fcl[k])} {float(fc[k]):.4f} {float(fb[k,0]):.1f} {float(fb[k,1]):.1f} "
                 f"{float(fb[k,2]):.1f} {float(fb[k,3]):.1f}" for k in order]
        rows.append({"image_id": iid, "PredictionString": " ".join(parts)})
        n_fused_finding += 1
    out = Path(out_path)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[wbf] {len(inp_paths)} inputs iou={iou_thr} -> {n_fused_finding}/{len(rows)} finding -> {out}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="WBF ensemble of submission CSVs")
    ap.add_argument("--inputs", nargs="+", required=True, help=">=2 submission CSVs to fuse")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iou", type=float, default=0.55, help="WBF clustering IoU threshold")
    ap.add_argument("--conf-skip", type=float, default=0.0, help="drop fused boxes below this conf")
    ap.add_argument("--max-det", type=int, default=50)
    args = ap.parse_args()
    if len(args.inputs) < 2:
        raise SystemExit("need >=2 inputs for ensemble")
    ensemble(args.inputs, args.out, args.iou, args.conf_skip, args.max_det)


if __name__ == "__main__":
    main()
