"""Linear-probe validation of cached RAD-DINO features.

RAD-DINO official protocol (HF model card, verified 2026-06-24): the
checkpoint was selected by **linear probing** on validation sets, and
"fine-tuning is typically not necessary". We therefore measure feature
quality with linear probes on the frozen cache — not with norm saliency
(raw patch-token L2 norm does NOT localize lesions; measured ratio 0.879).

Two probes + one determinism check:

  image-level
      mean-pool patch tokens -> (768,) -> StandardScaler + LogisticRegression,
      5-fold CV. Reports any-finding AUC and 14-class one-vs-rest macro-AUC.
      Answers: "is the frozen feature discriminative at image level?"

  patch-level (dense)
      per patch (37,37,768) -> in-box? y/n. Image-grouped 80/20 split (no
      patch leakage). Reports AUC + AP + CAM IoU. Answers: "do patch tokens
      carry dense localization signal (can they localize lesions)?"

  determinism
      one image, two RAD-DINO bf16 forward passes -> max|delta| + allclose.
      Answers: "is the cache reproducible (same input -> same output)?"

torch / transformers are imported lazily inside ``determinism_recheck`` so
the rest of the module (and the test suite) stays GPU-free.

Usage:
    python -m src.eval.probe_features
    python -m src.eval.probe_features --max-images 15000 --max-patch-images 600 --skip-det
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config
from ..data.features_dataset import FEAT_DIM, NUM_PATCHES, FeatureStore, train_labels

NUM_CLASSES = config.NUM_CLASSES  # 14 (exclude No finding)
SEED = config.SEED


# ---------------------------------------------------------------------------
# image-level linear probe
# ---------------------------------------------------------------------------
def _image_labels(ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Build (any_finding [N], multilabel one-hot [N,14]) aligned to ``ids``."""
    _boxes, meta = train_labels()
    meta = meta.set_index("image_id").loc[ids]
    y_any = meta["any_finding"].to_numpy(dtype=np.int8)
    y_multi = np.zeros((len(ids), NUM_CLASSES), dtype=np.int8)
    boxes = _boxes[_boxes["image_id"].isin(ids)]
    idx_of = {iid: k for k, iid in enumerate(ids)}
    for iid, c in zip(boxes["image_id"].to_numpy(), boxes["class_id"].to_numpy()):
        k = idx_of.get(iid)
        if k is not None and 0 <= int(c) < NUM_CLASSES:
            y_multi[k, int(c)] = 1
    return y_any, y_multi


def probe_image_level(max_images: int, store: FeatureStore | None = None) -> dict:
    store = store or FeatureStore("train")
    ids = store.ids()[:max_images]
    X = store.pooled_matrix(ids)                       # (N,feat_dim) f32
    y_any, y_multi = _image_labels(ids)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # any-finding binary AUC
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    proba_any = cross_val_predict(clf, X, y_any, cv=skf,
                                  method="predict_proba", n_jobs=-1)[:, 1]
    auc_any = float(roc_auc_score(y_any, proba_any))

    # 14-class one-vs-rest macro AUC (multilabel -> plain KFold, not stratified)
    ovr = OneVsRestClassifier(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        n_jobs=1,
    )
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    dec = cross_val_predict(ovr, X, y_multi, cv=kf,
                            method="decision_function", n_jobs=-1)
    per_auc: list[float] = []
    for c in range(NUM_CLASSES):
        pos = int(y_multi[:, c].sum())
        if pos == 0 or pos == len(y_multi):
            continue
        per_auc.append(float(roc_auc_score(y_multi[:, c], dec[:, c])))
    macro_auc = float(np.mean(per_auc))

    print(
        f"[image-level] N={len(ids)} | any-finding AUC={auc_any:.4f} "
        f"| 14-class macro-AUC={macro_auc:.4f} (over {len(per_auc)} classes)"
    )
    names = config.CLASS_NAMES
    idx = 0
    for c in range(NUM_CLASSES):
        pos = int(y_multi[:, c].sum())
        if pos == 0 or pos == len(y_multi):
            continue
        print(f"    class {c:>2} {names[c]:<22} n_pos={pos:<5} AUC={per_auc[idx]:.4f}")
        idx += 1
    return {
        "n_images": len(ids),
        "any_finding_auc": auc_any,
        "macro_auc_14class": macro_auc,
        "n_classes_scored": len(per_auc),
    }


# ---------------------------------------------------------------------------
# patch-level dense probe
# ---------------------------------------------------------------------------
def _build_patch_set(store: FeatureStore, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for iid in ids:
        f = store.get(str(iid))
        sp = f.spatial().reshape(NUM_PATCHES, FEAT_DIM)
        m = f.patch_in_box_mask().reshape(-1)
        xs.append(sp)
        ys.append(m)
    return np.concatenate(xs, 0), np.concatenate(ys, 0)


def probe_patch_level(max_images: int, store: FeatureStore | None = None) -> dict:
    store = store or FeatureStore("train")
    pos_ids = np.array(store.ids(positive_only=True))
    rng = np.random.default_rng(SEED)
    rng.shuffle(pos_ids)
    sel = pos_ids[:max_images]
    n_tr = int(len(sel) * 0.8)
    tr, va = sel[:n_tr], sel[n_tr:]

    Xtr, ytr = _build_patch_set(store, tr)
    Xva, yva = _build_patch_set(store, va)

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xva)[:, 1]
    auc = float(roc_auc_score(yva, proba))
    ap = float(average_precision_score(yva, proba))

    # CAM IoU: threshold per-image prob map at 0.5, IoU vs true box mask
    n_patches = NUM_PATCHES
    ious: list[float] = []
    off = 0
    for iid in va:
        f = store.get(str(iid))
        m = f.patch_in_box_mask().reshape(-1).astype(bool)
        p = proba[off:off + n_patches] >= 0.5
        off += n_patches
        inter = int((p & m).sum())
        uni = int((p | m).sum())
        if uni == 0:
            ious.append(1.0)  # both empty (shouldn't happen — positive image)
        else:
            ious.append(inter / uni)
    cam_iou = float(np.mean(ious))

    print(
        f"[patch-level] images tr={len(tr)} va={len(va)} "
        f"| patches tr={Xtr.shape[0]} va={Xva.shape[0]} "
        f"in-box prior={ytr.mean():.3f}\n"
        f"    AUC={auc:.4f} | AP={ap:.4f} (baseline AP~{ytr.mean():.3f}) "
        f"| CAM IoU@0.5={cam_iou:.4f}"
    )
    return {
        "n_train_images": int(len(tr)),
        "n_val_images": int(len(va)),
        "n_train_patches": int(Xtr.shape[0]),
        "n_val_patches": int(Xva.shape[0]),
        "in_box_prior": float(ytr.mean()),
        "auc": auc,
        "ap": ap,
        "cam_iou_at_0.5": cam_iou,
    }


# ---------------------------------------------------------------------------
# determinism recheck (GPU)
# ---------------------------------------------------------------------------
def determinism_recheck(image_id: str | None = None) -> dict:
    import torch  # lazy: keeps the rest of the module GPU-free
    from transformers import AutoModel

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")

    from ..data import features as F
    model = (AutoModel.from_pretrained(config.RADDINO_MODEL)
             .to(device).to(torch.bfloat16).eval())
    mean = torch.tensor(F.RADDINO_MEAN, device=device)
    std = torch.tensor(F.RADDINO_STD, device=device)
    store = FeatureStore("train")

    iid = image_id or store.ids()[0]
    png = config.png_path("train", iid)
    img = F.load_one(png)  # 518px fast path used at cache time

    def run() -> np.ndarray:
        t = torch.from_numpy(img).to(device).permute(2, 0, 1).float().unsqueeze(0)
        t = ((t / 255.0 - mean) / std).to(torch.bfloat16)
        with torch.inference_mode():
            return (model(pixel_values=t)
                    .last_hidden_state[:, 1:, :]   # drop CLS
                    .to(torch.float32).cpu().numpy())

    a = run()
    b = run()
    max_diff = float(np.abs(a - b).max())
    allclose = bool(np.allclose(a, b, atol=1e-3, rtol=1e-3))
    print(f"[determinism] image={iid} max|d|={max_diff:.2e} allclose={allclose}")
    return {"image_id": iid, "max_abs_diff": max_diff, "allclose_atol1e-3": allclose}


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Frozen feature quality + reusability validation")
    ap.add_argument("--max-images", type=int, default=15000, help="image-level probe sample")
    ap.add_argument("--max-patch-images", type=int, default=600, help="patch-level probe sample")
    ap.add_argument("--skip-det", action="store_true", help="skip GPU determinism recheck")
    args = ap.parse_args()

    store = FeatureStore("train")
    report: dict = {"backbone": "raddino"}
    print("=" * 60, "\n[1/3] image-level linear probe")
    report["image_level"] = probe_image_level(args.max_images, store)
    print("=" * 60, "\n[2/3] patch-level dense probe")
    report["patch_level"] = probe_patch_level(args.max_patch_images, store)
    if not args.skip_det:
        print("=" * 60, "\n[3/3] determinism recheck (GPU)")
        report["determinism"] = determinism_recheck()
    else:
        print("=" * 60, "\n[3/3] determinism skipped (--skip-det)")

    out = config.META_DIR / "feature_validation.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=" * 60)
    print(f"[validate_features] report -> {out}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
