"""Independent val evaluation — VOC 2010 mAP@IoU>0.4 on ORIGINAL train.csv boxes.

Why this exists
---------------
YOLO's training val mAP (0.382 @0.5) uses ``fused_boxes.parquet`` (WBF-fused
labels) as GT — but those fused boxes ARE the training labels, so the val
score is a self-scoring circle: the model is evaluated against the very
labels it was trained to predict. The 0.382 is inflated and hides the true
gap to Kaggle LB (0.205).

This script scores the trained YOLO against the RAW multi-annotator
``train.csv`` boxes (original px, classes 0-13 only — class 14 No-finding
rows carry NaN coords and have no GT box, exactly as Kaggle scores), using
the Kaggle metric: VOC 2010 all-points mAP @ IoU>0.4. The result is the
closest local proxy for LB without test labels.

GT vs training labels: raw train.csv boxes are per-radiologist (multiple
overlapping boxes per lesion); fused_boxes are WBF-consensed. Scoring
against raw boxes is stricter (more GT) and independent of training.

Usage:
    python -m src.eval.val_drift --weights runs/detect/vinbig/yolo26l_imgsz1024-2/weights/best.pt
    python -m src.eval.val_drift --weights ... --limit 50   # quick smoke check
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config

VAL_IMG_DIR: Path = config.OUT / "yolo" / "images" / "val"


def _load_val_gt(val_ids: list[str]) -> dict[str, np.ndarray]:
    """Raw train.csv boxes per val image: {image_id: (N,5) [cls,x1,y1,x2,y2]}.

    class 14 (No finding) rows have NaN coords -> dropped. Boxes stay in
    original-image px (train.csv native space == YOLO orig_shape space).
    """
    df = pd.read_csv(config.TRAIN_CSV)
    df = df[df["class_id"] != config.NO_FINDING_ID]
    df = df[df["image_id"].isin(val_ids)]
    gt: dict[str, np.ndarray] = {}
    for iid, g in df.groupby("image_id"):
        boxes = g[["class_id", "x_min", "y_min", "x_max", "y_max"]].to_numpy(dtype=np.float32)
        gt[str(iid)] = boxes  # (N,5)
    return gt


def _predict_val(weights: str, val_ids: list[str], imgsz: int, conf: float,
                 iou: float, device: int) -> dict[str, list[tuple[int, float, np.ndarray]]]:
    """YOLO predict on val images -> {image_id: [(cls, conf, xyxy orig-px)]}."""
    from ultralytics import YOLO
    model = YOLO(weights)
    out: dict[str, list[tuple[int, float, np.ndarray]]] = {}
    import torch
    for n, iid in enumerate(val_ids, 1):
        src = config.png_path("train", iid)  # val images are train-split PNGs
        r = model.predict(source=str(src), imgsz=imgsz, conf=conf, iou=iou,
                          device=device, half=True, max_det=50, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            out[iid] = []
        else:
            xyxy = r.boxes.xyxy.cpu().numpy()           # orig px (no canvas)
            confs = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(np.int64)
            out[iid] = list(zip(cls.tolist(), confs.tolist(), xyxy.tolist()))
        if n % 100 == 0:
            print(f"[eval_val] predict {n}/{len(val_ids)}", flush=True)
            torch.cuda.empty_cache()
    return out


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """IoU between (Na,4) and (Nb,4) xyxy -> (Na,Nb)."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    a = boxes_a[:, None, :]  # (Na,1,4)
    b = boxes_b[None, :, :]  # (1,Nb,4)
    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(inter_x2 - inter_x1, 0, None) * np.clip(inter_y2 - inter_y1, 0, None)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def _voc_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    """VOC 2010 all-points interpolation AP (matches official VOCdevkit VOCap)."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def eval_map(preds: dict[str, list], gts: dict[str, np.ndarray],
             iou_thr: float = 0.4) -> tuple[float, dict[int, float]]:
    """VOC 2010 mAP@IoU>0.4, per-class AP. Greedy match by confidence desc."""
    aps: dict[int, float] = {}
    for c in range(config.NUM_CLASSES):
        # collect predictions for class c across all images: (conf, iid, is_tp)
        cls_preds: list[tuple[float, str, bool]] = []
        n_gt = 0
        for iid, plist in preds.items():
            gt_c = gts.get(iid, np.zeros((0, 5), dtype=np.float32))
            gt_c = gt_c[gt_c[:, 0] == c]
            n_gt += len(gt_c)
            det_c = [(conf, box) for (cls, conf, box) in plist if cls == c]
            det_c.sort(key=lambda x: -x[0])  # conf desc
            if len(gt_c) == 0:
                # no GT for this class in this image -> all preds are FP
                for conf, _ in det_c:
                    cls_preds.append((conf, iid, False))
                continue
            gt_boxes = gt_c[:, 1:5]
            matched = np.zeros(len(gt_boxes), dtype=bool)
            for conf, box in det_c:
                ious = _iou_matrix(np.array([box], dtype=np.float32), gt_boxes)[0]
                # greedy: best unmatched GT above thr
                order = np.argsort(-ious)
                tp = False
                for j in order:
                    if ious[j] >= iou_thr and not matched[j]:
                        matched[j] = True
                        tp = True
                        break
                cls_preds.append((conf, iid, tp))
        if n_gt == 0:
            continue  # class absent from val GT -> exclude from mAP (NaN)
        cls_preds.sort(key=lambda x: -x[0])
        tp = np.array([1 if p[2] else 0 for p in cls_preds], dtype=np.float32)
        fp = 1.0 - tp
        cum_tp = np.cumsum(tp)
        cum_fp = np.cumsum(fp)
        rec = cum_tp / n_gt
        prec = cum_tp / (cum_tp + cum_fp + 1e-12)
        aps[c] = _voc_ap(rec, prec)
    mAP = float(np.mean(list(aps.values()))) if aps else 0.0
    return mAP, aps


def main() -> None:
    ap = argparse.ArgumentParser(description="Independent val mAP@0.4 (raw train.csv GT)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="subset for smoke check")
    args = ap.parse_args()

    val_ids = sorted(p.stem for p in VAL_IMG_DIR.glob("*.png"))
    if args.limit:
        val_ids = val_ids[: args.limit]
    print(f"[eval_val] {len(val_ids)} val images, GT from raw train.csv (classes 0-13)", flush=True)

    gts = _load_val_gt(val_ids)
    n_gt_boxes = sum(len(v) for v in gts.values())
    print(f"[eval_val] GT: {len(gts)} images with boxes, {n_gt_boxes} raw boxes total", flush=True)

    preds = _predict_val(args.weights, val_ids, args.imgsz, args.conf, args.iou, args.device)
    n_pred = sum(len(v) for v in preds.values())
    print(f"[eval_val] preds: {n_pred} boxes total", flush=True)

    mAP, aps = eval_map(preds, gts, iou_thr=0.4)
    print(f"\n[eval_val] === VOC 2010 mAP@IoU>0.4 (raw train.csv GT) ===")
    print(f"[eval_val] mAP = {mAP:.4f}")
    print("[eval_val] per-class AP:")
    for c in range(config.NUM_CLASSES):
        if c in aps:
            print(f"[eval_val]   {c:2d} {config.CLASS_NAMES[c]:25s} {aps[c]:.4f}")
        else:
            print(f"[eval_val]   {c:2d} {config.CLASS_NAMES[c]:25s}   (no GT in val)")
    print(f"\n[eval_val] compare: YOLO training val mAP@0.5 = 0.382 (fused_boxes GT, self-scoring)")
    print(f"[eval_val]          independent mAP@0.4      = {mAP:.4f} (raw train.csv GT)")


if __name__ == "__main__":
    main()
