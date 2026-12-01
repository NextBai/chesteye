"""Stage 1: any-finding classifier (frozen RAD-DINO features + linear head).

Role
----
The competition scores only the 14 abnormality classes (0-13); a "No finding"
image has no ground-truth boxes (class 14 rows carry NaN coords). Predicting
real boxes on a no-finding image therefore injects pure false positives that
crater precision under mAP @ IoU>0.4 (verified 2026-06-24 on the Kaggle
Evaluation page). Stage 1 is the filter that sends only finding images to the
Stage 2 detector, and emits `14 1 0 0 1 1` for the rest.

Design
------
Frozen RAD-DINO patch tokens (cached, no GPU) -> mean-pool -> (768,) ->
StandardScaler + LogisticRegression. The linear probe in ``validate_features``
already measured any-finding AUC 0.982 on this exact representation, so a
linear head is sufficient for Stage 1. No backbone forward is needed at train
or inference time — everything reads the feature cache.

Threshold
---------
Chosen on out-of-fold predictions to maximise F1. A recall-weighted point
(recall>=0.95) is also recorded because missing a finding image (-> it gets the
no-finding placeholder -> 0 AP for its true boxes) is the expensive error. The
threshold is persisted so it can be re-tuned once Stage 2's precision/recall
trade-off is known.

Outputs (under data/processed/meta/)
------------------------------------
- stage1_model.joblib        fitted {scaler, logreg} pipeline
- stage1_threshold.json      {threshold, f1, precision, recall, auc, ...}
- stage1_oof.parquet         image_id, proba, y_true  (CV out-of-fold)
- stage1_test.parquet        image_id, proba, pred    (test predictions)
- stage1_report.json         full metrics report

Usage
-----
    python -m src.detect.stage1_classifier
    python -m src.detect.stage1_classifier --cv-folds 5 --threshold f1
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config
from ..data.features_dataset import FeatureStore, train_labels

SEED: int = config.SEED
THRESHOLD_F1: str = "f1"
THRESHOLD_RECALL95: str = "recall95"


@dataclass(frozen=True)
class Stage1Result:
    """Summary of a Stage-1 training run."""

    auc: float
    average_precision: float
    threshold: float
    f1: float
    precision: float
    recall: float
    filter_rate: float          # fraction of train predicted no-finding
    n_train: int
    n_positive: int


def _load_train_xy() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return (ids, X (N,768) f32, y (N,) int8 any-finding) for the train split."""
    store = FeatureStore("train")
    ids = store.ids()
    X = store.pooled_matrix(ids)
    _boxes, meta = train_labels()
    meta = meta.set_index("image_id").loc[ids]
    y = meta["any_finding"].to_numpy(dtype=np.int8)
    return ids, X, y


def _new_classifier() -> object:
    """StandardScaler + LogisticRegression — same head as the validation probe."""
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def _oof_proba(X: np.ndarray, y: np.ndarray, n_folds: int) -> np.ndarray:
    """Out-of-fold positive-class probability via stratified k-fold CV."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    return cross_val_predict(
        _new_classifier(), X, y, cv=skf, method="predict_proba", n_jobs=-1
    )[:, 1]


def choose_threshold(oof_proba: np.ndarray, y: np.ndarray, mode: str) -> dict:
    """Pick a decision threshold on OOF predictions.

    ``f1``      -> threshold maximising F1.
    ``recall95``-> lowest threshold keeping recall >= 0.95 (catch findings),
                   report the resulting precision / F1.
    Returns a dict with threshold + operating-point metrics.
    """
    if mode == THRESHOLD_F1:
        prec, rec, thr = precision_recall_curve(y, oof_proba)
        f1s = 2 * prec * rec / np.where(prec + rec == 0, 1, prec + rec)
        best = int(np.argmax(f1s))
        threshold = float(thr[best]) if best < len(thr) else 0.5
    elif mode == THRESHOLD_RECALL95:
        prec, rec, thr = precision_recall_curve(y, oof_proba)
        # recall is returned descending (1.0 -> 0.0); thresholds ascending.
        # Keep the highest threshold that still satisfies recall>=0.95, i.e.
        # the last index in the >=0.95 run — not the first (which sits at
        # recall~=1.0 / threshold~=0 and degenerates to "no filtering").
        ok = np.where(rec >= 0.95)[0]
        idx = int(ok[-1]) if len(ok) else int(np.argmax(rec))
        threshold = float(thr[idx]) if idx < len(thr) else 0.5
    else:
        raise ValueError(f"unknown threshold mode {mode!r}")
    pred = (oof_proba >= threshold).astype(np.int8)
    return {
        "threshold": threshold,
        "f1": float(f1_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "filter_rate": float((pred == 0).mean()),
    }


def train_stage1(cv_folds: int, threshold_mode: str) -> tuple[Stage1Result, object, np.ndarray, np.ndarray, list[str]]:
    """Fit Stage 1 on the full train split; return metrics + fitted model + OOF."""
    ids, X, y = _load_train_xy()
    oof = _oof_proba(X, y, cv_folds)
    auc = float(roc_auc_score(y, oof))
    ap = float(average_precision_score(y, oof))
    th = choose_threshold(oof, y, threshold_mode)
    model = _new_classifier().fit(X, y)
    result = Stage1Result(
        auc=auc,
        average_precision=ap,
        threshold=th["threshold"],
        f1=th["f1"],
        precision=th["precision"],
        recall=th["recall"],
        filter_rate=th["filter_rate"],
        n_train=len(ids),
        n_positive=int(y.sum()),
    )
    return result, model, oof, y, ids


def predict_test(model: object, threshold: float) -> pd.DataFrame:
    """Predict any-finding probability on the test split."""
    store = FeatureStore("test")
    ids = store.ids()
    X = store.pooled_matrix(ids)
    proba = model.predict_proba(X)[:, 1]
    return pd.DataFrame({
        "image_id": ids,
        "proba": proba,
        "pred": (proba >= threshold).astype(np.int8),
    })


def load_stage1() -> tuple[object, float]:
    """Load the persisted model + threshold for downstream (Stage 2 / inference)."""
    model = joblib.load(config.META_DIR / "stage1_model.joblib")
    threshold = float(
        json.loads((config.META_DIR / "stage1_threshold.json").read_text())["threshold"]
    )
    return model, threshold


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 any-finding classifier")
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--threshold", choices=(THRESHOLD_F1, THRESHOLD_RECALL95), default=THRESHOLD_F1)
    args = ap.parse_args()

    result, model, oof, y, ids = train_stage1(args.cv_folds, args.threshold)

    print(
        f"[stage1] N={result.n_train} pos={result.n_positive} ({result.n_positive/result.n_train:.1%})\n"
        f"    AUC={result.auc:.4f} | AP={result.average_precision:.4f}\n"
        f"    thr={result.threshold:.4f} ({args.threshold}) | F1={result.f1:.4f} "
        f"| P={result.precision:.4f} | R={result.recall:.4f}\n"
        f"    filter_rate={result.filter_rate:.1%} of train -> no-finding placeholder"
    )

    config.META_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.META_DIR / "stage1_model.joblib")
    (config.META_DIR / "stage1_threshold.json").write_text(
        json.dumps({
            "threshold": result.threshold,
            "mode": args.threshold,
            "f1": result.f1,
            "precision": result.precision,
            "recall": result.recall,
            "filter_rate": result.filter_rate,
            "auc": result.auc,
        }, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame({"image_id": ids, "proba": oof, "y_true": y}).to_parquet(
        config.META_DIR / "stage1_oof.parquet", index=False
    )

    test_df = predict_test(model, result.threshold)
    test_df.to_parquet(config.META_DIR / "stage1_test.parquet", index=False)
    print(f"[stage1] test predictions: {len(test_df)} images, "
          f"{int(test_df['pred'].sum())} sent to Stage 2 "
          f"({test_df['pred'].mean():.1%})")

    report = {
        "train": {
            "n": result.n_train, "n_positive": result.n_positive,
            "auc": result.auc, "average_precision": result.average_precision,
            "threshold": result.threshold, "threshold_mode": args.threshold,
            "f1": result.f1, "precision": result.precision, "recall": result.recall,
            "filter_rate": result.filter_rate,
        },
        "test": {
            "n": int(len(test_df)),
            "n_predicted_finding": int(test_df["pred"].sum()),
            "finding_rate": float(test_df["pred"].mean()),
        },
        "cv_folds": args.cv_folds,
        "seed": SEED,
    }
    (config.META_DIR / "stage1_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"[stage1] report -> {config.META_DIR / 'stage1_report.json'}")


if __name__ == "__main__":
    main()
