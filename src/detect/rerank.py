"""14-class multi-label classifier + confidence re-ranking (3rd-place recipe).

Why this exists
---------------
3rd place (0.348/0.305) showed that **multiplying** detector box
confidence by a 14-class classifier score (re-ranking, not box removal) lifts
public LB by +0.058. The competition metric is AUC-like rank-order (
7th place, 1st place "No Penalty For Adding More Bbox"), so re-ranking
confidence — without touching box geometry — is the one post-processing lever
that works. This is NOT the refuted NMS/box-expand family (inference-side box
geometry, LB -0.022); re-ranking only scales confidence, leaving boxes in place.

3rd used EfficientNet-B4 (AUC ~0.97 class14). We upgrade to a frozen RAD-DINO
linear probe (image-level any-finding AUC 0.982, 14-class macro-AUC 0.919 per
validate_features) — already cached, CPU-only, <1 min.

Pipeline
--------
1. train_14class(): RAD-DINO pooled (768,) -> StandardScaler + OvR LogReg
   14-class multi-label (label=1 if >=1 rad annotated that class). 5-fold OOF
   macro-AUC; full-fit -> test predictions -> test_14class.parquet.
2. rerank(): read a YOLO submission + 14-class test preds, for each box
   new_conf = conf * p(cls)**alpha. Emit a new submission for LB verify.

Caveat: 3rd reports the public gain did NOT generalize to private (+0.011
only). LB double-score is mandatory; pick alpha on LB, not CV.

Usage
-----
    python -m src.detect.rerank train                 # train 14-class, write test preds
    python -m src.detect.rerank apply --sub sub_rare_tta.csv --alpha 1.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config
from ..data.features_dataset import FeatureStore
from .prediction_string import NO_FINDING_ROW, parse as parse_ps

SEED: int = config.SEED
N_CLASSES: int = config.NUM_CLASSES  # 14


def _new_14class() -> object:
    """StandardScaler + OvR LogReg — multi-label 14-class linear head."""
    return make_pipeline(
        StandardScaler(),
        OneVsRestClassifier(LogisticRegression(max_iter=2000), n_jobs=-1),
    )


def _build_14class_labels(train_ids: list[str]) -> np.ndarray:
    """Multi-label (N,14) indicator: 1 if >=1 rad annotated that class on the image.

    Sourced from raw train.csv (multi-annotator), class 14 (No finding) dropped.
    This is the OvR binarisation of 3rd's 1/0.67/0.33 soft label — a linear
    probe consumes binary targets; the soft label only helps a fine-tuned CNN.
    """
    df = pd.read_csv(config.TRAIN_CSV)
    df = df[df["class_id"] < config.NO_FINDING_ID]
    df = df.dropna(subset=["x_min", "y_min", "x_max", "y_max"])
    df = df[df["image_id"].astype(str).isin(set(train_ids))]
    present = df.groupby(["image_id", "class_id"]).size().reset_index(name="n")
    y = np.zeros((len(train_ids), N_CLASSES), dtype=np.int8)
    id_idx = {iid: i for i, iid in enumerate(train_ids)}
    for iid, c in zip(present["image_id"].astype(str), present["class_id"]):
        y[id_idx[iid], int(c)] = 1
    return y


def train_14class(cv_folds: int = 5) -> dict:
    """Fit 14-class OvR on RAD-DINO pooled features; OOF AUC + test predictions."""
    store = FeatureStore("train")
    ids = store.ids()
    X = store.pooled_matrix(ids)            # (15000, 768) f32
    y = _build_14class_labels(ids)          # (15000, 14) int8
    print(f"[rerank-train] X={X.shape} y={y.shape} "
          f"pos_per_class={y.sum(axis=0).tolist()}", flush=True)

    # OOF macro-AUC (manual KFold — cross_val_predict + OvR predict_proba 2D)
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    oof = np.zeros_like(y, dtype=np.float32)
    for fold, (tr, va) in enumerate(kf.split(X)):
        m = _new_14class().fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])
        print(f"[rerank-train] fold {fold+1}/{cv_folds} done", flush=True)

    aucs = []
    for c in range(N_CLASSES):
        if y[:, c].sum() > 0:
            aucs.append(roc_auc_score(y[:, c], oof[:, c]))
    macro_auc = float(np.mean(aucs))
    per_class = {config.CLASS_NAMES[c]: float(a) for c, a in enumerate(aucs)}
    print(f"[rerank-train] OOF macro-AUC={macro_auc:.4f} "
          f"(validate_features probe was 0.919)", flush=True)

    # full-fit + test predictions
    model = _new_14class().fit(X, y)
    test_store = FeatureStore("test")
    test_ids = test_store.ids()
    Xt = test_store.pooled_matrix(test_ids)
    test_proba = model.predict_proba(Xt)    # (3000, 14)
    test_df = pd.DataFrame(test_proba, columns=[f"p{c}" for c in range(N_CLASSES)])
    test_df.insert(0, "image_id", test_ids)
    out = config.META_DIR / "test_14class.parquet"
    test_df.to_parquet(out, index=False)
    joblib.dump(model, config.META_DIR / "rerank_14class.joblib")
    print(f"[rerank-train] test preds {test_proba.shape} -> {out}", flush=True)

    report = {"macro_auc": macro_auc, "per_class_auc": per_class,
              "n_train": len(ids), "cv_folds": cv_folds}
    (config.META_DIR / "rerank_14class_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


def _rerank_row(pred_str: str, probs: np.ndarray, alpha: float) -> str:
    """Re-rank one image's PredictionString: new_conf = conf * p(cls)**alpha.

    Box geometry is untouched; only confidence is rescaled. No-finding rows
    pass through unchanged (no boxes to re-rank).
    """
    tokens_iter = parse_ps(pred_str)
    if not tokens_iter:
        return pred_str
    out = []
    for tokens in tokens_iter:
        cls = int(tokens[0])
        conf = float(tokens[1])
        if 0 <= cls < N_CLASSES:
            conf *= float(probs[cls]) ** alpha
        out.append(f"{cls} {conf:.4f} {tokens[2]} {tokens[3]} {tokens[4]} {tokens[5]}")
    return " ".join(out)


def rerank(submission_csv: str | Path, alpha: float = 0.1,
           out_csv: str | Path | None = None) -> Path:
    """Apply 14-class re-ranking to a YOLO submission CSV."""
    sub = pd.read_csv(submission_csv)
    probs_df = pd.read_parquet(config.META_DIR / "test_14class.parquet")
    pcols = [f"p{c}" for c in range(N_CLASSES)]
    probs_df = probs_df.set_index("image_id")[pcols]
    new_rows = []
    for r in sub.itertuples(index=False):
        iid = str(r.image_id)
        ps = r.PredictionString
        if iid in probs_df.index and ps != NO_FINDING_ROW:
            ps = _rerank_row(ps, probs_df.loc[iid].to_numpy(dtype=np.float32), alpha)
        new_rows.append({"image_id": iid, "PredictionString": ps})
    out = Path(out_csv) if out_csv else Path(submission_csv).with_name(
        Path(submission_csv).stem + f"_rerank{alpha}.csv")
    pd.DataFrame(new_rows).to_csv(out, index=False)
    print(f"[rerank] alpha={alpha} {submission_csv} -> {out}", flush=True)
    return out


def _soft_gate_row(pred_str: str, p_find: float, probs: np.ndarray,
                   beta_find: float, beta_cls: float) -> str:
    """Soft-gate one image: new_conf = conf * p(find)**β1 * p(cls)**β2.

    Box geometry untouched; only confidence rescaled. Continuous p(find)
    replaces the 0/1 hard gate — low-p(find) images get all boxes suppressed,
    recovering the filter effect without discarding borderline findings.
    """
    tokens_iter = parse_ps(pred_str)
    if not tokens_iter:
        return pred_str
    pf = float(p_find)
    out = []
    for tokens in tokens_iter:
        cls = int(tokens[0])
        conf = float(tokens[1])
        if 0 <= cls < N_CLASSES:
            conf *= (pf ** beta_find) * (float(probs[cls]) ** beta_cls)
        out.append(f"{cls} {conf:.4f} {tokens[2]} {tokens[3]} {tokens[4]} {tokens[5]}")
    return " ".join(out)


def soft_gate(submission_csv: str | Path, beta_find: float = 0.1,
              beta_cls: float = 0.1, out_csv: str | Path | None = None) -> Path:
    """7th-place-style soft-gate: new_conf = conf * p(find)**β1 * p(cls)**β2.

    Applied to a ``--no-gate`` submission (all images, raw boxes). Replaces the
    hard Stage-1 0/1 filter with a continuous p(find) weight, so the ~5% finding
    images the recall95 gate misses still contribute boxes (weighted by their
    modest p(find)). p(find) <- stage1_test.parquet[proba]; p(cls) <-
    test_14class.parquet. Box geometry untouched (not the refuted NMS family).
    """
    sub = pd.read_csv(submission_csv)
    find_s = pd.read_parquet(config.META_DIR / "stage1_test.parquet").set_index("image_id")["proba"]
    pcols = [f"p{c}" for c in range(N_CLASSES)]
    cls_df = pd.read_parquet(config.META_DIR / "test_14class.parquet").set_index("image_id")[pcols]
    new_rows = []
    for r in sub.itertuples(index=False):
        iid = str(r.image_id)
        ps = r.PredictionString
        if iid in find_s.index and ps != NO_FINDING_ROW:
            ps = _soft_gate_row(ps, find_s.loc[iid],
                                cls_df.loc[iid].to_numpy(dtype=np.float32),
                                beta_find, beta_cls)
        new_rows.append({"image_id": iid, "PredictionString": ps})
    tag = f"sg{beta_find}_{beta_cls}"
    out = Path(out_csv) if out_csv else Path(submission_csv).with_name(
        Path(submission_csv).stem + f"_{tag}.csv")
    pd.DataFrame(new_rows).to_csv(out, index=False)
    print(f"[soft-gate] βf={beta_find} βc={beta_cls} {submission_csv} -> {out}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="14-class re-ranking (3rd-place recipe)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train", help="train 14-class + write test preds")
    a = sub.add_parser("apply", help="re-rank a submission CSV")
    a.add_argument("--sub", required=True, help="input submission CSV")
    a.add_argument("--alpha", type=float, default=0.1,
                   help="temperature: new_conf=conf*p(cls)**alpha (公開方案常用 0.1 溫和雙贏; 3rd 名用 1.0，private 退)")
    a.add_argument("--out", default=None)
    sg = sub.add_parser("softgate", help="soft-gate a --no-gate submission (7th-place 做法)")
    sg.add_argument("--sub", required=True, help="input --no-gate submission CSV")
    sg.add_argument("--bf", type=float, default=0.1, help="β1 p(find) exponent")
    sg.add_argument("--bc", type=float, default=0.1, help="β2 p(cls) exponent")
    sg.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.cmd == "train":
        train_14class()
    elif args.cmd == "softgate":
        soft_gate(args.sub, args.bf, args.bc, args.out)
    else:
        rerank(args.sub, args.alpha, args.out)


if __name__ == "__main__":
    main()
