"""GPU-free tests for src.detect.rerank.py (14-class re-ranking logic).

Run:  python -m pytest tests/test_rerank.py -v

Validates the re-ranking contract: confidence is rescaled by p(cls)**alpha
while box geometry (coords, count, no-finding rows) is preserved exactly.
The 14-class classifier training is GPU-free but slow (~1 min); these tests
exercise only the deterministic re-rank function on synthetic data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.detect.rerank import _rerank_row, N_CLASSES
from src.detect.prediction_string import NO_FINDING_ROW as NO_FINDING


def _make_sub(tmp_path, rows: list[dict]) -> str:
    p = tmp_path / "sub.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return str(p)


def test_rerank_scales_confidence_by_probs() -> None:
    """new_conf = conf * p(cls)**alpha — the 3rd-place recipe."""
    ps = np.zeros(N_CLASSES, dtype=np.float32)
    ps[0] = 0.5  # class 0 prob
    row = "0 0.8000 100 200 300 400"   # cls=0, conf=0.8
    out = _rerank_row(row, ps, alpha=1.0)
    # 0.8 * 0.5**1.0 = 0.4
    assert out == "0 0.4000 100 200 300 400"


def test_rerank_alpha_temperature() -> None:
    """alpha<1 is milder (closer to 1.0); alpha=0.1 dampens less than alpha=1.0."""
    ps = np.zeros(N_CLASSES, dtype=np.float32)
    ps[3] = 0.25
    row = "3 1.0000 10 20 30 40"
    mild = _rerank_row(row, ps, alpha=0.1)
    hard = _rerank_row(row, ps, alpha=1.0)
    mild_conf = float(mild.split()[1])
    hard_conf = float(hard.split()[1])
    # 0.25**0.1 ≈ 0.871 > 0.25**1.0 = 0.25
    assert mild_conf > hard_conf
    assert abs(hard_conf - 0.25) < 1e-4


def test_rerank_preserves_box_geometry() -> None:
    """Re-ranking must NOT touch box coords or count — only confidence."""
    ps = np.full(N_CLASSES, 0.9, dtype=np.float32)
    row = "0 0.5000 100 200 300 400 3 0.3000 500 600 700 800"
    out = _rerank_row(row, ps, alpha=0.1)
    o_tokens = out.split()
    assert len(o_tokens) == 12  # 2 boxes * 6 cols, count preserved
    # coords unchanged (indices 2-5 and 8-11)
    assert o_tokens[2:6] == ["100", "200", "300", "400"]
    assert o_tokens[8:12] == ["500", "600", "700", "800"]


def test_rerank_no_finding_row_passthrough() -> None:
    """No-finding dummy row passes through unchanged (no boxes to re-rank)."""
    ps = np.full(N_CLASSES, 0.5, dtype=np.float32)
    out = _rerank_row(NO_FINDING, ps, alpha=1.0)
    assert out == NO_FINDING


def test_rerank_empty_row_passthrough() -> None:
    """Empty PredictionString passes through."""
    ps = np.full(N_CLASSES, 0.5, dtype=np.float32)
    assert _rerank_row("", ps, alpha=1.0) == ""


def test_rerank_class_out_of_range_unchanged_conf() -> None:
    """An unexpected class id (e.g. 14 in a finding row) leaves conf untouched."""
    ps = np.zeros(N_CLASSES, dtype=np.float32)
    row = "14 0.9000 0 0 1 1"
    out = _rerank_row(row, ps, alpha=1.0)
    assert out == "14 0.9000 0 0 1 1"


def test_rerank_end_to_end_csv(tmp_path) -> None:
    """Full rerank() on a tiny CSV: no-finding rows unchanged, finding rows scaled."""
    from src.detect.rerank import rerank
    # fake 14-class test preds parquet
    probs = pd.DataFrame({
        "image_id": ["img_a", "img_b"],
        **{f"p{c}": [0.5, 0.5] for c in range(N_CLASSES)},
    })
    probs.to_parquet(tmp_path / "test_14class.parquet", index=False)
    # monkeypatch config.META_DIR via tmp via module-level path
    import src.detect.rerank as R
    orig = R.config.META_DIR
    R.config.META_DIR = tmp_path
    try:
        sub = _make_sub(tmp_path, [
            {"image_id": "img_a", "PredictionString": "0 0.8000 1 2 3 4"},
            {"image_id": "img_b", "PredictionString": NO_FINDING},
        ])
        out = rerank(sub, alpha=1.0, out_csv=str(tmp_path / "out.csv"))
        df = pd.read_csv(out)
        # img_a: 0.8 * 0.5 = 0.4
        assert df.loc[0, "PredictionString"].startswith("0 0.4000")
        # img_b: no-finding passthrough
        assert df.loc[1, "PredictionString"] == NO_FINDING
    finally:
        R.config.META_DIR = orig
