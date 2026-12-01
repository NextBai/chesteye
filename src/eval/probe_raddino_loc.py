"""RAD-DINO localization probe — feasibility gate for path-B (RAD-DINO backbone).

Question
--------
Path B proposes swapping YOLO26l's ImageNet CNN backbone for a frozen RAD-DINO
ViT to let a medical-pretrained encoder learn CXR lesion features. Before
spending ~4 GPU-hr on the full refactor (RAD-DINO→YOLO neck fusion + retrain),
this probe answers the **one question that kills the whole path if negative**:

    Do RAD-DINO's patch features carry *localization* signal, or only
    global classification signal (which Stage-1 gate already exploits at
    AUC 0.982)?

CAM IoU 0.335 (<0.4 scoring threshold) already hints the answer is "weak
localization". This probe measures it directly at patch level.

Method
------
1. Sample N train images, extract RAD-DINO (37x37, 768) patch features.
2. Label each of the 1369 patches: in_box=1 if its grid cell center falls
   inside any fused GT box, else 0. (Patch-level binary localization.)
3. 5-fold OOF logistic regression on the 768-dim patch features -> in_box.
4. Report AUC. AUC >> 0.5 => localization signal exists, path B worth the
   refactor. AUC ≈ 0.5 => RAD-DINO is classification-only, path B dies here.

This is a *necessary-not-sufficient* gate: passing means localization signal
exists, not that a full YOLO-neck fusion will beat the CNN baseline. But
failing means the refactor is guaranteed wasted.

Usage
-----
    python -m src.eval.probe_raddino_loc --n 200
"""
from __future__ import annotations

import argparse
from pathlib import Path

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
from ..data.features import load_one

GRID: int = config.RADDINO_PATCH_GRID  # 37
N_PATCHES: int = GRID * GRID           # 1369


def _patch_in_box_grid(boxes: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Return (1369,) int8: 1 if patch cell center falls inside any box.

    Patch grid is 37x37 over the RAD-DINO 518x518 input. But features.py
    resizes the ORIGINAL image to 518 (shortest edge) then center-crops, so
    the grid maps to the cropped 518 space, NOT the original px space of the
    GT boxes. We approximate by scaling box coords from original (w,h) to the
    518-crop via the same resize+crop transform, then testing cell centers.

    This is an approximation (center-crop offset), sufficient for a go/no-go
    signal probe — we only need to know if *any* localization signal exists.
    """
    # RAD-DINO transform: resize shortest_edge=518, center-crop 518x518.
    scale = 518.0 / float(min(img_w, img_h))
    nh, nw = int(round(img_h * scale)), int(round(img_w * scale))
    top = (nh - 518) // 2
    left = (nw - 518) // 2
    # boxes (N,4) in original px -> crop px
    cb = boxes.astype(np.float64).copy()
    cb[:, 0] = cb[:, 0] * scale - left
    cb[:, 1] = cb[:, 1] * scale - top
    cb[:, 2] = cb[:, 2] * scale - left
    cb[:, 3] = cb[:, 3] * scale - top
    # patch cell centers in 518 space
    cell = 518.0 / GRID
    ys = (np.arange(GRID) + 0.5) * cell
    xs = (np.arange(GRID) + 0.5) * cell
    gx, gy = np.meshgrid(xs, ys)  # (37,37)
    cx = gx.ravel()  # (1369,)
    cy = gy.ravel()
    label = np.zeros(N_PATCHES, dtype=np.int8)
    for x1, y1, x2, y2 in cb:
        label |= ((cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)).astype(np.int8)
    return label


def _extract_one(model: AutoModel, png_path: Path) -> np.ndarray:
    """Return (1369,768) float16 patch features for one image."""
    img = load_one(png_path)  # (518,518,3) uint8 RGB
    from PIL import Image
    pil = Image.fromarray(img)
    proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
    inputs = proc(images=pil, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model(**inputs)
    lhs = out.last_hidden_state  # (1, 1370, 768) = CLS + 1369 patches
    patches = lhs[0, 1:, :].cpu().to(torch.float16).numpy()  # (1369,768)
    return patches


def run(n: int = 200, device: int = 0) -> None:
    fb = pd.read_parquet(config.META_DIR / "fused_boxes.parquet")
    meta = pd.read_parquet(config.META_DIR / "image_meta.parquet")
    finding = meta[meta["any_finding"] == 1]["image_id"].astype(str).tolist()
    finding = [i for i in finding if (config.PNG_DIR / "train" / f"{i}.png").exists()]
    rng = np.random.RandomState(config.SEED)
    sample = list(rng.choice(finding, size=min(n, len(finding)), replace=False))
    print(f"[probe] sampling {len(sample)} finding images (of {len(finding)} available)")

    model = AutoModel.from_pretrained("microsoft/rad-dino").to(f"cuda:{device}").eval()
    torch.set_float32_matmul_precision("high")

    X_all, y_all = [], []
    for k, iid in enumerate(sample, 1):
        boxes = fb[fb["image_id"].astype(str) == iid][
            ["x_min", "y_min", "x_max", "y_max"]].to_numpy()
        m = meta[meta["image_id"].astype(str) == iid].iloc[0]
        label = _patch_in_box_grid(boxes, int(m["width"]), int(m["height"]))
        feats = _extract_one(model, config.png_path("train", iid))
        X_all.append(feats)
        y_all.append(label)
        if k % 25 == 0:
            print(f"[probe] {k}/{len(sample)} done", flush=True)

    X = np.vstack(X_all).astype(np.float32)  # (N*1369, 768)
    y = np.concatenate(y_all)                # (N*1369,)
    pos = y.sum()
    print(f"[probe] X={X.shape} y={y.shape} in_box_pos={pos} ({pos/len(y):.1%})")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    oof = np.zeros(len(y), dtype=np.float32)
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, n_jobs=-1))
        clf.fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    auc = roc_auc_score(y, oof)
    print(f"[probe] patch-level in_box OOF AUC = {auc:.4f}")
    print(f"[probe] verdict: {'LOCALIZATION SIGNAL EXISTS — path B worth refactor' if auc > 0.65 else 'WEAK/NO localization — path B likely dies here (RAD-DINO is classification-only)'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="RAD-DINO localization probe (path-B gate)")
    ap.add_argument("--n", type=int, default=200, help="sample size (finding images)")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    run(args.n, args.device)


if __name__ == "__main__":
    main()
