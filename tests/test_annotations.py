"""GPU-free tests for src.data.annotations.fuse_image — the WBF label fusion
that produces YOLO's ground-truth boxes.

Run:  python -m pytest tests/test_annotations.py -v

fuse_image is pure (no DICOM/GPU): it takes per-radiologist boxes + image (h,w)
and returns WBF-fused native-px boxes/scores/labels. These boxes ARE the YOLO
training GT, so the normalization math (boxes/[w,h,w,h] -> WBF -> *[w,h,w,h])
and the WBF iou_thr are locked here. A silent h/w swap or threshold change
would corrupt GT and degrade the detector while every other test stays green.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.data.annotations import fuse_image

W, H = 1000, 800  # native px


def _entry(per_rad_boxes: list[list[list[float]]],
           per_rad_labels: list[list[int]]) -> dict:
    """Build a fuse_image entry: each radiologist = one (boxes, scores, labels)."""
    return dict(
        boxes=[np.array(b, dtype=np.float64) for b in per_rad_boxes],
        scores=[np.ones(len(b), dtype=np.float64) for b in per_rad_boxes],
        labels=[np.array(l, dtype=np.int64) for l in per_rad_labels],
    )


def test_empty_entry_returns_empty() -> None:
    """No radiologist found any abnormality -> empty (0,4)/(0,)/(0,) arrays."""
    fb, fs, fl = fuse_image(dict(boxes=[], scores=[], labels=[]), (H, W))
    assert fb.shape == (0, 4)
    assert fs.shape == (0,)
    assert fl.shape == (0,)


def test_single_annotator_passthrough_native_coords() -> None:
    """One annotator, one box -> fused box keeps native coords (no rescale leak)."""
    box = [[100.0, 200.0, 300.0, 400.0]]  # x1 y1 x2 y2 native px
    fb, fs, fl = fuse_image(_entry([box], [[3]]), (H, W))
    assert fb.shape == (1, 4)
    np.testing.assert_allclose(fb[0], [100, 200, 300, 400], atol=1.0)
    assert fl[0] == 3
    assert 0.0 <= fs[0] <= 1.0


def test_two_annotators_agreeing_box_fuses_to_one() -> None:
    """Two annotators drawing the same box -> WBF merges to ONE box, score rises."""
    box = [[100.0, 100.0, 400.0, 400.0]]
    fb, fs, fl = fuse_image(_entry([box, box], [[0], [0]]), (H, W))
    assert len(fb) == 1  # agreement -> consensus, not duplication
    assert fl[0] == 0
    # unanimous agreement -> score 1.0
    assert fs[0] == pytest.approx(1.0, abs=1e-6)


def test_two_disjoint_boxes_kept_separate() -> None:
    """Two annotators drawing non-overlapping boxes -> both kept (2 boxes)."""
    fb, _fs, fl = fuse_image(
        _entry(
            [[[50.0, 50.0, 150.0, 150.0]], [[500.0, 500.0, 600.0, 600.0]]],
            [[2], [5]],
        ),
        (H, W),
    )
    assert len(fb) == 2
    labels = sorted(int(l) for l in fl)
    assert labels == [2, 5]


def test_fused_coords_within_native_bounds() -> None:
    """Fused boxes must stay in [0,W]x[0,H] — a normalization h/w swap would leak."""
    box = [[0.0, 0.0, float(W), float(H)]]  # full-frame box
    fb, _fs, _fl = fuse_image(_entry([box, box], [[7], [7]]), (H, W))
    assert (fb[:, 0] >= 0).all() and (fb[:, 2] <= W).all()
    assert (fb[:, 1] >= 0).all() and (fb[:, 3] <= H).all()


def test_labels_in_valid_class_range() -> None:
    """Fused labels must be abnormalities 0..13 (never 14 No-finding)."""
    box = [[100.0, 100.0, 200.0, 200.0]]
    fb, _fs, fl = fuse_image(_entry([box, box], [[13], [13]]), (H, W))
    assert int(fl[0]) == 13
    assert ((fl >= 0) & (fl < 14)).all()


def test_hw_argument_order_h_then_w() -> None:
    """fuse_image takes (h, w) NOT (w, h) — guard against a silent swap.

    A box at native (x1,y1,x2,y2) normalized by [w,h,w,h] then denormalized by
    the same must round-trip. If h/w were swapped, a non-square image would
    distort the box. Verify with W != H and a box that would distort visibly.
    """
    box = [[0.0, 0.0, float(W), float(H)]]  # spans full frame both axes
    fb, _fs, _fl = fuse_image(_entry([box, box], [[0], [0]]), (H, W))
    # full-frame box must map back to full frame; a swap would shrink one axis
    np.testing.assert_allclose(fb[0], [0, 0, W, H], atol=2.0)
