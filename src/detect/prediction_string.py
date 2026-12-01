"""Shared Kaggle PredictionString parse/render (single source of truth).

The VinBigData submission format is a space-separated row of 6-column
detections:  class_id conf x_min y_min x_max y_max  (original-image px).
A no-finding image carries the single placeholder ``NO_FINDING_ROW``.

Before this module, the placeholder string and the 6-col slicing were
copy-pasted across yolo_infer / rerank / specialist_merge + 2 tests (6
sites). Any one drifting silently produced a malformed submission scored 0
by Kaggle. This module is the one place that contract lives.
"""
from __future__ import annotations

from .. import config

PREDICTION_COLS: int = 6
NO_FINDING_ROW: str = f"{config.NO_FINDING_ID} 1 0 0 1 1"


def parse(prediction_string: str) -> list[list[str]]:
    """Parse a PredictionString into a list of [cls, conf, x1, y1, x2, y2] tokens.

    A no-finding / empty row yields []. Tokens stay as strings (the caller
    decides per-field coercion); the 6-col grouping is enforced here.
    """
    s = prediction_string.strip()
    if not s or s == NO_FINDING_ROW:
        return []
    toks = s.split()
    return [toks[i:i + PREDICTION_COLS] for i in range(0, len(toks), PREDICTION_COLS)]


def render(boxes: list[list[str]]) -> str:
    """Inverse of parse: join 6-col box token lists back to a PredictionString.

    Empty -> the no-finding placeholder row.
    """
    if not boxes:
        return NO_FINDING_ROW
    return " ".join(" ".join(b) for b in boxes)
