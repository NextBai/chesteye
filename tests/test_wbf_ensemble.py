"""Regression tests for the submission-CSV WBF ensemble.

These cover the pure fusion path that turns two Kaggle PredictionString CSVs
into one; it previously had no direct tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.detect.prediction_string import NO_FINDING_ROW
from src.detect.wbf_ensemble import _iou, _parse, ensemble, wbf_one_image


def test_parse_no_finding_and_boxes() -> None:
    assert _parse(NO_FINDING_ROW) == []
    assert _parse("") == []
    parsed = _parse("0 0.9 1 2 3 4 1 0.8 5 6 7 8")
    assert parsed == [
        (0, 0.9, 1.0, 2.0, 3.0, 4.0),
        (1, 0.8, 5.0, 6.0, 7.0, 8.0),
    ]


def test_iou_identical_disjoint_and_partial() -> None:
    a = np.array([[0.0, 0.0, 10.0, 10.0]])
    assert _iou(a, a)[0, 0] == pytest.approx(1.0)
    assert _iou(a, np.array([[20.0, 20.0, 30.0, 30.0]]))[0, 0] == 0.0
    # 50 px overlap, 150 px union.
    assert _iou(a, np.array([[5.0, 0.0, 15.0, 10.0]]))[0, 0] == pytest.approx(1.0 / 3.0)


def test_wbf_fuses_same_class_and_averages_confidence() -> None:
    boxes = [np.array([[10.0, 10.0, 20.0, 20.0]]), np.array([[10.0, 10.0, 20.0, 20.0]])]
    confs = [np.array([0.8]), np.array([0.4])]
    classes = [np.array([0]), np.array([0])]

    fused_boxes, fused_confs, fused_classes = wbf_one_image(boxes, confs, classes)

    assert fused_boxes.shape == (1, 4)
    np.testing.assert_allclose(fused_boxes[0], [10.0, 10.0, 20.0, 20.0])
    assert fused_confs[0] == pytest.approx(0.6)
    assert fused_classes.tolist() == [0]


def test_wbf_keeps_different_classes_separate() -> None:
    boxes = [np.array([[10.0, 10.0, 20.0, 20.0]]), np.array([[10.0, 10.0, 20.0, 20.0]])]
    confs = [np.array([0.8]), np.array([0.4])]
    classes = [np.array([0]), np.array([1])]

    _, fused_confs, fused_classes = wbf_one_image(boxes, confs, classes)

    assert fused_classes.tolist() == [0, 1]
    np.testing.assert_allclose(fused_confs, [0.4, 0.2])


def test_wbf_per_class_iou_override_fuses_borderline_boxes() -> None:
    boxes = [np.array([[0.0, 0.0, 10.0, 10.0]]), np.array([[5.0, 0.0, 15.0, 10.0]])]
    confs = [np.array([0.9]), np.array([0.8])]
    classes = [np.array([0]), np.array([0])]

    _, default_confs, _ = wbf_one_image(boxes, confs, classes)
    _, override_confs, _ = wbf_one_image(
        boxes, confs, classes, per_class_iou={0: 0.3}
    )

    assert len(default_confs) == 2
    assert len(override_confs) == 1
    assert override_confs[0] == pytest.approx(0.85)


def test_wbf_empty_input_is_empty() -> None:
    fused_boxes, fused_confs, fused_classes = wbf_one_image([], [], [])
    assert fused_boxes.shape == (0, 4)
    assert fused_confs.shape == (0,)
    assert fused_classes.shape == (0,)


def test_ensemble_writes_fused_and_no_finding_rows(tmp_path) -> None:
    model_a = pd.DataFrame(
        {
            "image_id": [1, 2, 3],
            "PredictionString": [
                "0 0.8 10 10 20 20",
                NO_FINDING_ROW,
                "0 0.8 10 10 20 20 1 0.6 30 30 40 40",
            ],
        }
    )
    model_b = pd.DataFrame(
        {
            "image_id": [1, 2, 3],
            "PredictionString": [
                "0 0.4 10 10 20 20",
                NO_FINDING_ROW,
                "0 0.4 10 10 20 20 1 0.2 30 30 40 40",
            ],
        }
    )
    a_path = tmp_path / "a.csv"
    b_path = tmp_path / "b.csv"
    out_path = tmp_path / "out.csv"
    model_a.to_csv(a_path, index=False)
    model_b.to_csv(b_path, index=False)

    ensemble([str(a_path), str(b_path)], str(out_path))

    out = pd.read_csv(out_path).set_index("image_id")
    assert out.loc[1, "PredictionString"].startswith("0 0.6000 10.0 10.0 20.0 20.0")
    assert out.loc[2, "PredictionString"] == NO_FINDING_ROW
    row3 = out.loc[3, "PredictionString"]
    assert "0 0.6000" in row3
    assert "1 0.4000" in row3
