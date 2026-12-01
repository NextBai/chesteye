"""YOLO26 inference + VinBigData submission.

Runs the trained YOLO26 on test PNGs and emits the Kaggle PredictionString:
    class_id confidence x_min y_min x_max y_max   (space-sep, 6 cols/det)

Box coordinates are in ORIGINAL IMAGE PIXELS. ultralytics rescales
r.boxes.xyxy back to orig_shape automatically, and Kaggle scores in orig-px
space (train.csv boxes are orig px). Do NOT project to a canvas — an earlier
draft multiplied by a 1024 canvas, collapsing every box into the top-left
corner of the ~2836x2336 image and scoring 0.06 LB.

Two-stage filter: the RAD-DINO Stage-1 any-finding classifier (AUC 0.982)
gates each test image. pred==0 -> "14 1 0 0 1 1" dummy, skip YOLO. This
prevents pure false positives on the ~70% no-finding test images (the
1st/2nd-place-proven classifier-gate topology). RAD-DINO is a FILTER, never
a box producer (frozen CAM IoU 0.335 < 0.4 scoring threshold).

Usage:
    python -m src.detect.yolo_infer --weights runs/detect/vinbig/yolo26l_imgsz1024/weights/best.pt
    python -m src.detect.yolo_infer --weights ... --conf 0.25 --imgsz 1024 --iou 0.5
    python -m src.detect.yolo_infer --weights ... --augment          # TTA (forces NMS head) -> LB 0.205
    python -m src.detect.yolo_infer --weights ... --out sub_tta.csv  # custom output name
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from .prediction_string import NO_FINDING_ROW
from .stage1_classifier import load_stage1

# NOTE: src.detect.raddino_fuse (torch-backed) is imported lazily inside
# infer() — it only needs to be in sys.modules so YOLO() can unpickle a fused
# best.pt. Importing it at module level would make this whole module require
# torch, which breaks the CPU-only test suite and CI.


def _load_stage1_test_gate() -> dict[str, int]:
    """Return {image_id: pred} from the Stage-1 any-finding classifier.

    pred==1 -> finding image -> run YOLO; pred==0 -> no-finding -> dummy row.
    Reuses the persisted model + threshold; regenerates test predictions if
    the cache is missing OR stale (threshold mode/value changed since the
    cache was written — a sidecar fingerprint prevents a retrained Stage 1
    from silently reusing the old gate).
    """
    cache = config.META_DIR / "stage1_test.parquet"
    sidecar = config.META_DIR / "stage1_test_cache_meta.json"
    thr_path = config.META_DIR / "stage1_threshold.json"
    thr_json = json.loads(thr_path.read_text()) if thr_path.exists() else {}
    fingerprint = {"mode": thr_json.get("mode"), "threshold": thr_json.get("threshold")}

    if cache.exists() and sidecar.exists():
        try:
            if json.loads(sidecar.read_text()) == fingerprint:
                df = pd.read_parquet(cache)
                return dict(zip(df["image_id"].astype(str), df["pred"].astype(int)))
        except (json.JSONDecodeError, KeyError):
            pass  # corrupt sidecar -> regenerate

    model, threshold = load_stage1()
    from .stage1_classifier import predict_test
    df = predict_test(model, threshold)
    df.to_parquet(cache, index=False)
    sidecar.write_text(json.dumps(fingerprint))
    return dict(zip(df["image_id"].astype(str), df["pred"].astype(int)))


def _to_prediction_string(boxes: np.ndarray, confs: np.ndarray,
                          cls: np.ndarray, max_det: int) -> str:
    """Build one image's PredictionString from YOLO outputs.

    boxes: (N,4) xyxy in ORIGINAL IMAGE PIXELS (YOLO native) — sent as-is.
    Empty -> no-finding dummy row.
    """
    if len(boxes) == 0:
        return NO_FINDING_ROW
    parts = [f"{int(c)} {float(s):.4f} {float(x1):.1f} {float(y1):.1f} {float(x2):.1f} {float(y2):.1f}"
             for (x1, y1, x2, y2), s, c in zip(boxes, confs, cls)]
    parts = parts[:max_det]
    return " ".join(parts) if parts else NO_FINDING_ROW


def infer(weights: str, conf: float = 0.2, iou: float = 0.5, imgsz: int = 1024,
          device: int = 0, max_det: int = 50, limit: int | None = None,
          out_csv: str | None = None, end2end: bool = True,
          augment: bool = False, gate_filter: bool = True) -> Path:
    """YOLO26 inference -> submission CSV.

    gate_filter=False (--no-gate) disables the hard Stage-1 filter and runs
    YOLO on ALL test images. Use this to emit raw boxes for downstream
    soft-gate re-ranking (new_conf = conf * p(find)^β1 * p(cls)^β2), which
    replaces the 0/1 hard gate with a continuous p(find) weight and can
    recover boxes on the ~5% finding images the recall95 gate misses.
    """
    from ultralytics import YOLO

    from . import raddino_fuse  # noqa: F401  — registers RadDinoYOLO for unpickling

    # TTA merges pre-NMS predictions across augmented views, so it is
    # incompatible with the NMS-free one-to-one (end2end=True) head —
    # force the one-to-many + NMS head when augment is on.
    if augment and end2end:
        end2end = False
        print("[yolo_infer] augment=True forces end2end=False (NMS head)", flush=True)

    model = YOLO(weights)
    test_ids = sorted(p.stem for p in (config.PNG_DIR / "test").glob("*.png"))
    if limit:
        test_ids = test_ids[:limit]
    # RAD-DINO Stage-1 gate: skip YOLO entirely on no-finding images.
    # --no-gate loads no gate dict; every image goes to YOLO (soft-gate path).
    gate = _load_stage1_test_gate() if gate_filter else {}
    n_gated = sum(1 for iid in test_ids if gate.get(iid, 1) == 0) if gate_filter else 0
    mode = "hard-gate" if gate_filter else "NO-gate (all to YOLO, for soft-gate)"
    print(f"[yolo_infer] {len(test_ids)} test images, conf={conf} iou={iou} imgsz={imgsz} "
          f"end2end={end2end} augment={augment} gate={mode} "
          f"| Stage1 gated {n_gated} no-finding -> {len(test_ids)-n_gated} to YOLO", flush=True)

    rows: list[dict] = []
    # One-at-a-time predict (not batched stream) — yolo26l on 32GB OOMs when
    # ultralytics batches high-res CXR PNGs. Per-image call frees VRAM each iter.
    import torch
    for n, iid in enumerate(test_ids, 1):
        if gate.get(iid, 1) == 0:
            rows.append({"image_id": iid, "PredictionString": NO_FINDING_ROW})
            continue
        r = model.predict(
            source=str(config.png_path("test", iid)),
            imgsz=imgsz, conf=conf, iou=iou, device=device, half=True,
            max_det=max_det, verbose=False,
            end2end=end2end, augment=augment,
        )[0]
        if r.boxes is None or len(r.boxes) == 0:
            ps = NO_FINDING_ROW
        else:
            xyxy = r.boxes.xyxy.cpu().numpy()           # (N,4) ORIGINAL px
            confs = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(np.int64)
            ps = _to_prediction_string(xyxy, confs, cls, max_det)
        rows.append({"image_id": iid, "PredictionString": ps})
        if n % 200 == 0:
            print(f"[yolo_infer] {n}/{len(test_ids)}", flush=True)
            torch.cuda.empty_cache()

    out = Path(out_csv) if out_csv else config.META_DIR / "submission_yolo.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    n_finding = sum(1 for r in rows if r["PredictionString"] != NO_FINDING_ROW)
    print(f"[yolo_infer] {n_finding}/{len(rows)} finding, {len(rows)-n_finding} no-finding -> {out}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO26 inference -> submission CSV")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--conf", type=float, default=0.2)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1024,
                    help="match train imgsz; 1280 OOMs yolo26l on 32GB")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max-det", type=int, default=50)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--end2end", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="NMS-free one-to-one head (default). --no-end2end for NMS head (required for --augment)")
    ap.add_argument("--augment", action="store_true",
                    help="TTA multi-scale + hflip (forces --no-end2end)")
    ap.add_argument("--no-gate", action="store_true",
                    help="disable Stage-1 hard gate; run YOLO on ALL images (emits raw boxes for soft-gate)")
    args = ap.parse_args()
    infer(args.weights, args.conf, args.iou, args.imgsz, args.device,
          args.max_det, args.limit, args.out, args.end2end, args.augment,
          gate_filter=not args.no_gate)


if __name__ == "__main__":
    main()
