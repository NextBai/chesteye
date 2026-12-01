"""Letterbox-feature sanity gate for path B (the real path-B killer).

The localization probe (probe_raddino_loc.py) passed at patch AUC 0.9345, but
that used features.py's centercrop-518 transform. The fusion design (path B,
docs/pathb_raddino_backbone.mmd) MUST run RAD-DINO on a LETTERBOX-518 input
(same full FOV as YOLO's 1024 letterbox, gray-pad not crop) — otherwise
centercrop drops ~18% horizontal FOV and misaligned features poison the YOLO
neck. Letterbox is a mild OOD perturbation on the frozen RAD-DINO (trained on
centercrop-518); if features degenerate, localization signal vanishes and path B
is dead BEFORE writing the fusion module.

This gate re-runs the in_box patch AUC on ~50 finding images using LETTERBOX-518
features. Pass (>0.85, near 0.9345) => letterbox transfer holds, proceed to
fusion. Collapse (toward 0.5) => STOP, fall back to centercrop+grid_sample
affine alignment (accept ~18% FOV loss).

Usage:
    python -m src.eval.probe_letterbox_gate --n 50
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoImageProcessor

from .. import config

GRID: int = config.RADDINO_PATCH_GRID
N_PATCHES: int = GRID * GRID
PAD_COLOR: int = 114  # ultralytics letterbox pad gray


def _letterbox518(img_rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Resize shortest edge to 518, pad to 518x518 with gray (NO crop).
    Returns (img518, scale, pad_top, pad_left). Full FOV preserved.
    """
    h, w = img_rgb.shape[:2]
    scale = 518.0 / float(max(h, w))  # fit longest -> <=518
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((518, 518, 3), PAD_COLOR, dtype=np.uint8)
    top = (518 - nh) // 2
    left = (518 - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, top, left


def _letterbox_patch_labels(boxes: np.ndarray, img_w: int, img_h: int,
                            scale: float, pad_top: int, pad_left: int) -> np.ndarray:
    """Box (orig px) -> letterbox-518 px -> 37x37 patch label. Clean affine."""
    cb = boxes.astype(np.float64).copy()
    cb[:, [0, 2]] = cb[:, [0, 2]] * scale + pad_left
    cb[:, [1, 3]] = cb[:, [1, 3]] * scale + pad_top
    cell = 518.0 / GRID
    ys = (np.arange(GRID) + 0.5) * cell
    xs = (np.arange(GRID) + 0.5) * cell
    gx, gy = np.meshgrid(xs, ys)
    cx, cy = gx.ravel(), gy.ravel()
    label = np.zeros(N_PATCHES, dtype=np.int8)
    for x1, y1, x2, y2 in cb:
        label |= ((cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)).astype(np.int8)
    return label


def _extract_letterbox(model, proc, png_path: Path) -> np.ndarray:
    img = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    lb, *_ = _letterbox518(img)
    from PIL import Image
    inputs = proc(images=Image.fromarray(lb), return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model(**inputs)
    return out.last_hidden_state[0, 1:, :].cpu().to(torch.float16).numpy()


def run(n: int = 50, device: int = 0) -> None:
    fb = pd.read_parquet(config.META_DIR / "fused_boxes.parquet")
    meta = pd.read_parquet(config.META_DIR / "image_meta.parquet")
    finding = meta[meta["any_finding"] == 1]["image_id"].astype(str).tolist()
    finding = [i for i in finding if (config.PNG_DIR / "train" / f"{i}.png").exists()]
    rng = np.random.RandomState(config.SEED)
    sample = list(rng.choice(finding, size=min(n, len(finding)), replace=False))
    print(f"[letterbox-gate] sampling {len(sample)} finding images")

    model = AutoModel.from_pretrained("microsoft/rad-dino").to(f"cuda:{device}").eval()
    proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    torch.set_float32_matmul_precision("high")

    X_all, y_all = [], []
    for k, iid in enumerate(sample, 1):
        boxes = fb[fb["image_id"].astype(str) == iid][
            ["x_min", "y_min", "x_max", "y_max"]].to_numpy()
        m = meta[meta["image_id"].astype(str) == iid].iloc[0]
        # letterbox scale depends on ORIGINAL w,h
        h, w = int(m["height"]), int(m["width"])
        scale = 518.0 / float(max(h, w))
        nh, nw = int(round(h * scale)), int(round(w * scale))
        pad_top, pad_left = (518 - nh) // 2, (518 - nw) // 2
        label = _letterbox_patch_labels(boxes, w, h, scale, pad_top, pad_left)
        feats = _extract_letterbox(model, proc, config.png_path("train", iid))
        X_all.append(feats)
        y_all.append(label)
        if k % 25 == 0:
            print(f"[letterbox-gate] {k}/{len(sample)}", flush=True)

    X = np.vstack(X_all).astype(np.float32)
    y = np.concatenate(y_all)
    pos = int(y.sum())
    print(f"[letterbox-gate] X={X.shape} y={y.shape} in_box_pos={pos} ({pos/len(y):.1%})")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    oof = np.zeros(len(y), dtype=np.float32)
    for tr, va in skf.split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        clf.fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    auc = roc_auc_score(y, oof)
    print(f"[letterbox-gate] LETTERBOX patch in_box OOF AUC = {auc:.4f}")
    print(f"[letterbox-gate] reference centercrop AUC = 0.9345")
    delta = auc - 0.9345
    if auc > 0.85:
        print(f"[letterbox-gate] PASS (Δ={delta:+.4f}): letterbox transfer holds -> PROCEED to fusion")
    elif auc > 0.65:
        print(f"[letterbox-gate] MARGINAL (Δ={delta:+.4f}): signal degraded but present -> cautious, consider centercrop fallback")
    else:
        print(f"[letterbox-gate] FAIL (Δ={delta:+.4f}): letterbox features degenerated -> STOP path B, use centercrop+grid_sample affine")


def main() -> None:
    ap = argparse.ArgumentParser(description="Letterbox-feature sanity gate (path-B killer check)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    run(args.n, args.device)


if __name__ == "__main__":
    main()
