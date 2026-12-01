"""GPU-free tests for src/detect/specialist_merge.py (3rd-place class-0 replace).

Run:  python -m pytest tests/test_specialist_merge.py -v

Validates the merge contract: main's class-0 boxes are replaced by the
specialist's class-0; all other classes pass through unchanged; no-finding
rows handled; box geometry preserved.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.detect.specialist_merge import merge
from src.detect.prediction_string import (
    NO_FINDING_ROW as NF,
    parse as _parse,
    render as _render,
)


def test_parse_no_finding() -> None:
    assert _parse(NF) == []
    assert _parse("") == []


def test_parse_boxes() -> None:
    boxes = _parse("0 0.5 1 2 3 4 3 0.6 5 6 7 8")
    assert len(boxes) == 2
    assert boxes[0] == ["0", "0.5", "1", "2", "3", "4"]
    assert boxes[1][0] == "3"


def test_render_empty_is_no_finding() -> None:
    assert _render([]) == NF


def test_render_roundtrip() -> None:
    ps = "0 0.5000 1 2 3 4 3 0.6000 5 6 7 8"
    assert _render(_parse(ps)) == ps


def test_class0_replaced(tmp_path) -> None:
    """Main's class-0 boxes swapped for specialist's; other classes kept."""
    main = pd.DataFrame([
        {"image_id": "a", "PredictionString": "0 0.8000 10 20 30 40 3 0.5000 50 60 70 80"},
        {"image_id": "b", "PredictionString": NF},
    ])
    spec = pd.DataFrame([
        {"image_id": "a", "PredictionString": "0 0.7000 11 22 33 44 2 0.9000 1 2 3 4"},
        {"image_id": "b", "PredictionString": "0 0.6000 5 6 7 8"},
    ])
    mp = tmp_path / "main.csv"; main.to_csv(mp, index=False)
    sp = tmp_path / "spec.csv"; spec.to_csv(sp, index=False)
    out = merge(str(mp), str(sp), str(tmp_path / "out.csv"))
    df = pd.read_csv(out).set_index("image_id")["PredictionString"].to_dict()
    a = _parse(df["a"])
    # class-0 from specialist (0.7000 11 22 33 44), class-3 from main kept, class-2 from spec dropped
    cls = sorted(b[0] for b in a)
    assert cls == ["0", "3"]
    c0 = [b for b in a if b[0] == "0"][0]
    assert c0[1] == "0.7000"          # specialist's conf
    assert c0[2:6] == ["11", "22", "33", "44"]  # specialist's coords
    c3 = [b for b in a if b[0] == "3"][0]
    assert c3[1] == "0.5000"          # main's class-3 untouched


def test_main_no_class0_passthrough(tmp_path) -> None:
    """Image with no class-0 in either -> other classes pass through."""
    main = pd.DataFrame([{"image_id": "a", "PredictionString": "3 0.5 1 2 3 4 7 0.6 5 6 7 8"}])
    spec = pd.DataFrame([{"image_id": "a", "PredictionString": NF}])
    mp = tmp_path / "m.csv"; main.to_csv(mp, index=False)
    sp = tmp_path / "s.csv"; spec.to_csv(sp, index=False)
    out = merge(str(mp), str(sp), str(tmp_path / "o.csv"))
    df = pd.read_csv(out)
    assert df.loc[0, "PredictionString"] == "3 0.5 1 2 3 4 7 0.6 5 6 7 8"


def test_specialist_adds_class0_to_no_finding_image(tmp_path) -> None:
    """If main says no-finding but specialist finds a class-0, it's added."""
    main = pd.DataFrame([{"image_id": "a", "PredictionString": NF}])
    spec = pd.DataFrame([{"image_id": "a", "PredictionString": "0 0.9 1 2 3 4"}])
    mp = tmp_path / "m.csv"; main.to_csv(mp, index=False)
    sp = tmp_path / "s.csv"; spec.to_csv(sp, index=False)
    out = merge(str(mp), str(sp), str(tmp_path / "o.csv"))
    df = pd.read_csv(out)
    assert df.loc[0, "PredictionString"] == "0 0.9 1 2 3 4"


def test_split_mismatch_raises(tmp_path) -> None:
    """Specialist with image_ids NOT in main = different split -> raise, not silent swap."""
    main = pd.DataFrame([{"image_id": "a", "PredictionString": "0 0.8 1 2 3 4"}])
    # 'b' is in specialist but not main -> looks like a train/test mix-up
    spec = pd.DataFrame([
        {"image_id": "a", "PredictionString": "0 0.7 1 2 3 4"},
        {"image_id": "b", "PredictionString": "0 0.9 5 6 7 8"},
    ])
    mp = tmp_path / "m.csv"; main.to_csv(mp, index=False)
    sp = tmp_path / "s.csv"; spec.to_csv(sp, index=False)
    with pytest.raises(RuntimeError, match="different split"):
        merge(str(mp), str(sp), str(tmp_path / "o.csv"))


def test_specialist_missing_image_drops_class0(tmp_path) -> None:
    """Specialist lacking an image main has -> main's class-0 is dropped (no
    specialist box to replace it). This is the existing merge semantics: class-0
    comes ONLY from the specialist, so a missing image -> no class-0. The
    split-mismatch guard above catches the dangerous reverse case (specialist
    has images main lacks); this direction is a safe no-op on class-0."""
    main = pd.DataFrame([
        {"image_id": "a", "PredictionString": "0 0.8 1 2 3 4 3 0.5 5 6 7 8"},
        {"image_id": "b", "PredictionString": "0 0.9 9 8 7 6"},  # b not in specialist
    ])
    spec = pd.DataFrame([{"image_id": "a", "PredictionString": "0 0.7 1 2 3 4"}])
    mp = tmp_path / "m.csv"; main.to_csv(mp, index=False)
    sp = tmp_path / "s.csv"; spec.to_csv(sp, index=False)
    out = merge(str(mp), str(sp), str(tmp_path / "o.csv"))
    df = pd.read_csv(out).set_index("image_id")["PredictionString"].to_dict()
    # b had only a class-0 box; with no specialist replacement it becomes no-finding.
    # a non-class-0 box would have survived, but b had none.
    assert _parse(df["b"]) == []
