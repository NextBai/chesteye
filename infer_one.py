"""Single-image detection demo — point IMAGE_PATH at one CXR, get boxes.

Root-level entry (mirrors the sibling NIH_WebAPP/infer.py edit-and-run pattern).
No CLI args — edit IMAGE_PATH below, then `python infer_one.py`.

Runs ONE image through the YOLO26l baseline detector and prints detected
abnormality boxes (class name + confidence + orig-px coords). This is the
detection analog of the sibling project's single-image classifier.

Scope (ponytail: minimal): YOLO detection only. The full competition chain
also applies a RAD-DINO Stage-1 any-finding gate (filter no-finding images),
14-class re-ranking, and Aortic specialist class-0 replace — those are batch
post-processing on a 3000-image submission, not per-image decisions, and are
skipped here. Add them if you need the exact LB pipeline on one image.

sm_120 guardrails: bf16, inference_mode, single-card, no DDP.

Usage:
    python infer_one.py            # uses IMAGE_PATH below
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# ── edit this ─────────────────────────────────────────────────────────
IMAGE_PATH = "data/processed/png/test/002a34c58c5b758217ed1f584ccbcfe9.png"
WEIGHTS = "runs/detect/vinbig/yolo26l_imgsz1024-2/weights/best.pt"
CONF = 0.2
IOU = 0.5
IMGSZ = 1024
# ──────────────────────────────────────────────────────────────────────

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.detect.yolo_infer import _to_prediction_string
from src.detect.prediction_string import parse as parse_ps


def main() -> None:
    img = Path(IMAGE_PATH)
    if not img.exists():
        sys.exit(f"ERROR: image not found: {img}\n  edit IMAGE_PATH at the top of infer_one.py")

    from ultralytics import YOLO
    import torch

    torch.set_float32_matmul_precision("high")
    model = YOLO(WEIGHTS)

    with torch.inference_mode():
        r = model.predict(source=str(img), imgsz=IMGSZ, conf=CONF, iou=IOU,
                          device=0, half=True, max_det=50, verbose=False)[0]

    if r.boxes is None or len(r.boxes) == 0:
        print(f"\n{'='*56}\n  No abnormalities detected (No-finding)\n{'='*56}")
        return

    xyxy = r.boxes.xyxy.cpu().numpy()        # (N,4) ORIGINAL px
    confs = r.boxes.conf.cpu().numpy()
    cls = r.boxes.cls.cpu().numpy().astype(np.int64)
    ps = _to_prediction_string(xyxy, confs, cls, 50)
    boxes = parse_ps(ps)

    print(f"\n{'='*56}")
    print(f"  VinBigData CXR detection  |  {Path(WEIGHTS).parent.parent.name}")
    print(f"  image: {IMAGE_PATH}")
    print(f"{'='*56}")
    print(f"  {'class':22s} {'conf':>6s}  {'x1':>7s} {'y1':>7s} {'x2':>7s} {'y2':>7s}")
    print(f"  {'-'*22} {'-'*6}  {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
    for b in boxes:
        c, cf = int(b[0]), float(b[1])
        x1, y1, x2, y2 = (float(v) for v in b[2:6])
        name = config.CLASS_NAMES[c] if c < len(config.CLASS_NAMES) else f"cls{c}"
        print(f"  {name:22s} {cf:6.3f}  {x1:7.1f} {y1:7.1f} {x2:7.1f} {y2:7.1f}")
    print(f"{'-'*56}")
    names = ", ".join(config.CLASS_NAMES[int(b[0])] for b in boxes) or "(none)"
    print(f"  {len(boxes)} finding(s): {names}")
    print(f"{'='*56}\n")


if __name__ == "__main__":
    main()
