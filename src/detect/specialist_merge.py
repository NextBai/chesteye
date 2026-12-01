"""Specialist class-0 replacement (3rd-place Aortic recipe).

3rd place: finetune a detector on non-R8/R9/R10 + class 0&2 only,
then REPLACE the main detector's class-0 (Aortic) predictions with the
specialist's. Class-0 had the worst CV/LB drift (CV 0.712 / LB 0.24) because
R8-10 draw small Aortic boxes while rare rads (test markers) draw large ones.

This module merges two submission CSVs:
  - main: full 14-class YOLO submission (baseline + rerank)
  - specialist: class-0&2-trained YOLO submission
Output: main with all class-0 boxes swapped for the specialist's class-0 boxes
(class-2 from specialist is dropped — only Aortic is replaced per 3rd recipe).

Usage:
    python -m src.detect.specialist_merge \
        --main sub_base_tta_rerank0.1.csv \
        --specialist sub_specialist.csv \
        --out sub_base_rerank_aortic.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .prediction_string import NO_FINDING_ROW, parse as parse_ps, render as render_ps

REPLACE_CLASS = 0  # Aortic — the only class 3rd replaced


def merge(main_csv: str | Path, specialist_csv: str | Path,
          out_csv: str | Path | None = None,
          replace_cls: int = REPLACE_CLASS) -> Path:
    """Replace main's class-`replace_cls` boxes with specialist's.

    Non-replace classes pass through from main unchanged. Specialist boxes of
    other classes are dropped (specialist only trained 0&2; we trust only its
    class-0 per 3rd recipe)."""
    main = pd.read_csv(main_csv)
    spec = pd.read_csv(specialist_csv).set_index("image_id")["PredictionString"].to_dict()
    # Trust-boundary guard: a specialist CSV with image_ids NOT in main means the
    # two submissions came from different splits (e.g. train vs test) — silently
    # merging would swap class-0 boxes against the wrong images. The reverse
    # (main has images specialist lacks) is a safe fallback: specialist.get(iid,
    # "") -> empty -> main's class-0 is kept, so we only assert the dangerous side.
    extra = set(spec) - set(main["image_id"].astype(str))
    if extra:
        raise RuntimeError(
            f"specialist CSV has {len(extra)} image_ids NOT in main "
            f"(e.g. {sorted(extra)[:3]}) — different split? Check --main/--specialist."
        )
    rows = []
    n_swapped = 0
    for r in main.itertuples(index=False):
        iid = str(r.image_id)
        main_boxes = parse_ps(r.PredictionString)
        kept = [b for b in main_boxes if int(b[0]) != replace_cls]
        spec_boxes = parse_ps(spec.get(iid, ""))
        spec_cls0 = [b for b in spec_boxes if int(b[0]) == replace_cls]
        merged = kept + spec_cls0
        if spec_cls0:
            n_swapped += 1
        rows.append({"image_id": iid, "PredictionString": render_ps(merged)})
    out = Path(out_csv) if out_csv else Path(main_csv).with_name(
        Path(main_csv).stem + f"_aortic.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[specialist_merge] swapped class{replace_cls} in {n_swapped}/{len(rows)} "
          f"images -> {out}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="3rd-place Aortic specialist class-0 replace")
    ap.add_argument("--main", required=True, help="main 14-class submission CSV")
    ap.add_argument("--specialist", required=True, help="specialist submission CSV")
    ap.add_argument("--out", default=None)
    ap.add_argument("--replace-cls", type=int, default=REPLACE_CLASS)
    args = ap.parse_args()
    merge(args.main, args.specialist, args.out, args.replace_cls)


if __name__ == "__main__":
    main()
