"""GPU-free unit tests for Stage 1 any-finding classifier.

Run:  python -m pytest tests/test_stage1.py -v

These tests exercise the threshold-selection logic (no I/O, no sklearn fit on
the full set) and the end-to-end train/predict contract on a tiny synthetic
feature matrix. They do NOT load torch or the RAD-DINO model.
"""
from __future__ import annotations

import numpy as np

from src.detect.stage1_classifier import (
    THRESHOLD_F1,
    THRESHOLD_RECALL95,
    Stage1Result,
    choose_threshold,
)


# -- threshold selection (pure logic) ---------------------------------------
def test_threshold_f1_returns_valid_operating_point() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=500).astype(np.int8)
    # make probabilities somewhat correlated with y so F1 is meaningful
    proba = np.clip(y * 0.6 + rng.normal(0, 0.2, 500), 0, 1)
    out = choose_threshold(proba, y, THRESHOLD_F1)
    assert 0.0 <= out["threshold"] <= 1.0
    assert 0.0 <= out["f1"] <= 1.0
    assert 0.0 <= out["precision"] <= 1.0
    assert 0.0 <= out["recall"] <= 1.0
    assert 0.0 <= out["filter_rate"] <= 1.0


def test_threshold_recall95_keeps_recall_high() -> None:
    """recall95 honours the recall bar and is at least as conservative as F1.

    recall95 picks the highest threshold with recall>=0.95 (more filtering,
    higher precision) — not strictly higher recall than the F1 point, which
    can itself already exceed 0.95.
    """
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=500).astype(np.int8)
    proba = np.clip(y * 0.6 + rng.normal(0, 0.2, 500), 0, 1)
    out = choose_threshold(proba, y, THRESHOLD_RECALL95)
    f1_out = choose_threshold(proba, y, THRESHOLD_F1)
    assert out["recall"] >= 0.95 - 1e-6          # honours the bar
    assert out["threshold"] >= f1_out["threshold"]  # at least as conservative


def test_threshold_recall95_does_not_degenerate() -> None:
    """recall95 must keep a meaningful filter, not collapse to threshold~0.

    Regression for the bug where taking ok[0] (recall~=1.0) produced
    threshold=0, filter_rate=0 i.e. no filtering at all.
    """
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=1000).astype(np.int8)
    proba = np.clip(y * 0.7 + rng.normal(0, 0.2, 1000), 0, 1)
    out = choose_threshold(proba, y, THRESHOLD_RECALL95)
    assert out["threshold"] > 0.0          # not degenerated to 0
    assert out["filter_rate"] > 0.0        # actually filters some no-finding images
    assert out["recall"] >= 0.95 - 1e-6    # honours the recall bar


def test_threshold_unknown_mode_raises() -> None:
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=50).astype(np.int8)
    proba = rng.random(50)
    try:
        choose_threshold(proba, y, "bogus")
    except ValueError:
        return
    raise AssertionError("expected ValueError for unknown threshold mode")


def test_threshold_perfect_separation() -> None:
    """Perfectly separated scores -> F1 = 1.0 at a clean threshold."""
    y = np.array([0] * 50 + [1] * 50, dtype=np.int8)
    proba = np.concatenate([np.zeros(50) + 0.1, np.ones(50) * 0.9])
    out = choose_threshold(proba, y, THRESHOLD_F1)
    assert out["f1"] == 1.0
    assert out["precision"] == 1.0
    assert out["recall"] == 1.0


# -- result dataclass contract ----------------------------------------------
def test_stage1_result_is_frozen() -> None:
    r = Stage1Result(
        auc=0.98, average_precision=0.97, threshold=0.4, f1=0.9,
        precision=0.88, recall=0.92, filter_rate=0.5, n_train=15000, n_positive=4394,
    )
    try:
        r.auc = 0.0  # type: ignore[misc]
    except Exception:
        return
    raise AssertionError("Stage1Result must be frozen")


# -- OOF / train contract (tiny end-to-end via monkeypatched loader) ---------
def test_train_stage1_end_to_end(monkeypatch) -> None:
    """End-to-end on 40 synthetic samples by stubbing the feature loader."""
    from src.detect import stage1_classifier as s1

    rng = np.random.default_rng(3)
    n, dim = 40, 8
    X = rng.standard_normal((n, dim)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int8)
    ids = [f"img{i:03d}" for i in range(n)]

    monkeypatch.setattr(s1, "_load_train_xy", lambda: (ids, X, y))
    monkeypatch.setattr(s1, "predict_test", lambda model, thr: None)

    result, model, oof, y_out, ids_out = s1.train_stage1(cv_folds=4, threshold_mode=THRESHOLD_F1)
    assert len(oof) == n
    assert len(ids_out) == n
    assert (y_out == y).all()
    assert 0.0 <= result.auc <= 1.0
    # OOF proba should track the true label signal -> AUC well above chance
    assert result.auc > 0.7
    # the fitted model can reproduce a decision on the train features
    pred = model.predict(X)
    assert pred.shape == (n,)
