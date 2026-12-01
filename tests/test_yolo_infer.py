"""GPU-free tests for src/detect/yolo_infer.py — the LB-critical submission path.

Run:  python -m pytest tests/test_yolo_infer.py -v

Tests the pure ``_to_prediction_string`` builder (format, empty->dummy,
max_det truncation) and the coordinate-passthrough invariant that
guards against the canvas-projection regression: an earlier draft
multiplied ``r.boxes.xyxy`` by a 1024 canvas, collapsing every box into
the top-left corner of the ~2836x2336 image and scoring 0.06 LB. No GPU,
no model, no data on disk — pure function contracts only.
"""
from __future__ import annotations

import numpy as np

from src.detect.yolo_infer import NO_FINDING_ROW, _to_prediction_string


def test_no_finding_row_matches_sample_submission() -> None:
    """The dummy row must match Kaggle's sample_submission format exactly."""
    assert NO_FINDING_ROW == "14 1 0 0 1 1"


def test_empty_boxes_emits_dummy() -> None:
    """A gated image whose YOLO returns no boxes gets the no-finding dummy."""
    empty = np.zeros((0, 4), dtype=np.float32)
    ps = _to_prediction_string(empty, np.zeros((0,)), np.zeros((0,), dtype=np.int64), 50)
    assert ps == NO_FINDING_ROW


def test_single_box_format() -> None:
    """One detection -> 'cls conf x1 y1 x2 y2', 6 space-separated cols."""
    boxes = np.array([[100.0, 200.0, 300.0, 400.0]], dtype=np.float32)
    confs = np.array([0.8123], dtype=np.float32)
    cls = np.array([3], dtype=np.int64)
    ps = _to_prediction_string(boxes, confs, cls, 50)
    parts = ps.split(" ")
    assert len(parts) == 6
    assert int(parts[0]) == 3
    assert float(parts[1]) == 0.8123
    assert float(parts[2]) == 100.0
    assert float(parts[3]) == 200.0
    assert float(parts[4]) == 300.0
    assert float(parts[5]) == 400.0


def test_multi_box_joined_space_separated() -> None:
    """Multiple detections concatenate as space-joined 6-col groups."""
    boxes = np.array([[10.0, 20.0, 30.0, 40.0], [50.0, 60.0, 70.0, 80.0]], dtype=np.float32)
    confs = np.array([0.9, 0.5], dtype=np.float32)
    cls = np.array([0, 7], dtype=np.int64)
    ps = _to_prediction_string(boxes, confs, cls, 50)
    assert len(ps.split(" ")) == 12  # 2 detections * 6 cols


def test_max_det_truncation() -> None:
    """max_det caps the number of detections emitted in the string."""
    n = 10
    boxes = np.tile(np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32), (n, 1))
    confs = np.full(n, 0.5, dtype=np.float32)
    cls = np.zeros(n, dtype=np.int64)
    ps = _to_prediction_string(boxes, confs, cls, max_det=3)
    assert len(ps.split(" ")) == 3 * 6  # capped at 3 detections


def test_coordinates_passed_through_unchanged() -> None:
    """REGRESSION: boxes are sent as-is in ORIGINAL px — no canvas projection.

    Coordinates larger than any 1024 canvas would allow. If a canvas
    multiplier were reintroduced (the 0.06 LB bug), these would be
    rescaled and this assert would catch it.
    """
    boxes = np.array([[2500.0, 2100.0, 2700.0, 2200.0]], dtype=np.float32)
    confs = np.array([0.7], dtype=np.float32)
    cls = np.array([8], dtype=np.int64)
    ps = _to_prediction_string(boxes, confs, cls, 50)
    parts = ps.split(" ")
    assert float(parts[2]) == 2500.0
    assert float(parts[3]) == 2100.0
    assert float(parts[4]) == 2700.0
    assert float(parts[5]) == 2200.0
