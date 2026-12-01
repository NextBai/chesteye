"""C1: SAM3 mask→tight-bbox refinement of YOLO boxes (2026-07-03).

The only unverified high-potential path under the 3-model constraint. SAM3
(HuggingFace facebook/sam3, gated model — accept the license and `huggingface-cli
login` before use) takes YOLO
boxes as bbox prompts, produces masks, and we replace each YOLO box with the
mask's tight bounding box. Mechanism: tighter box => higher IoU with GT =>
AP@0.4 up. This is an IoU mechanism, distinct from refuted conf-scaling /
geometric post-processing on the recall95 track.

Memory: 2026 Medical SAM3 (arXiv:2603.25945) confirms bbox-prompt lesion
segmentation works across datasets incl. lung.

Spike (default --limit 50): run SAM3 on 50 finding images, refine boxes,
emit CSV. Compare to baseline on Kaggle.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .. import config
from .prediction_string import NO_FINDING_ROW

NF = NO_FINDING_ROW


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / (ua + 1e-9)


def _parse(ps: str) -> list[list[float]]:
    if ps == NF or not str(ps).strip():
        return []
    toks = str(ps).split()
    return [[int(toks[i]), float(toks[i+1])] + [float(toks[i+2+j]) for j in range(4)]
            for i in range(0, len(toks), 6)]


def _tight_bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    """Mask (H,W) bool -> tight xyxy. None if empty."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def refine(src_csv: str, out_csv: str, limit: int | None = None,
           mask_thr: float = 0.5, device: int = 0) -> Path:
    from transformers import Sam3Model, Sam3Processor

    print("[sam3_refine] loading SAM3...", flush=True)
    model = Sam3Model.from_pretrained("facebook/sam3").to(f"cuda:{device}").eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    print("[sam3_refine] SAM3 ready", flush=True)

    df = pd.read_csv(src_csv)
    if limit:
        df = df.head(limit)
    out_rows = []
    n_refined = n_dropped = 0
    for n, (_, row) in enumerate(df.iterrows(), 1):
        iid = str(row["image_id"])
        ps = str(row["PredictionString"])
        dets = _parse(ps)
        if not dets:
            out_rows.append({"image_id": iid, "PredictionString": NF})
            continue
        img = Image.open(config.png_path("test", iid)).convert("RGB")
        W, H = img.size
        boxes = [[d[2], d[3], d[4], d[5]] for d in dets]
        inp = proc(images=img, input_boxes=[boxes], return_tensors="pt").to(f"cuda:{device}")
        with torch.no_grad():
            out = model(**inp)
        # GPU-fast path: use pred_masks (N,288,288) directly — find the SAM3
        # predicted mask whose box (pred_boxes) best matches each YOLO prompt
        # box, take its tight bbox in mask-space, scale to original px. Avoids
        # the slow CPU post_process mask upsampling (the prior bottleneck).
        pm = out.pred_masks[0]          # (N,288,288) on GPU
        pb = out.pred_boxes[0]          # (N,4) normalized 0-1 on GPU
        pb_px = pb * torch.tensor([W, H, W, H], device=pb.device)
        refined = []
        for d in dets:
            cls, conf = int(d[0]), float(d[1])
            ob = torch.tensor([d[2], d[3], d[4], d[5]], device=pb.device)
            # IoU of this YOLO box vs all SAM3 pred_boxes -> pick best match
            ixs = torch.arange(pb_px.shape[0], device=pb.device)
            ix1 = torch.maximum(ob[0], pb_px[:, 0]); iy1 = torch.maximum(ob[1], pb_px[:, 1])
            ix2 = torch.minimum(ob[2], pb_px[:, 2]); iy2 = torch.minimum(ob[3], pb_px[:, 3])
            inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
            ua = (ob[2]-ob[0])*(ob[3]-ob[1]) + (pb_px[:,2]-pb_px[:,0])*(pb_px[:,3]-pb_px[:,1]) - inter
            ious = inter / (ua + 1e-9)
            best = int(ious.argmax())
            if ious[best] < 0.1:
                # SAM3 disagrees with YOLO box -> keep original (bounded downside)
                refined.append([cls, conf, d[2], d[3], d[4], d[5]])
                continue
            # tight bbox of best mask in 288-space, scale to orig px
            m = pm[best] > mask_thr
            if m.sum() == 0:
                refined.append([cls, conf, d[2], d[3], d[4], d[5]])
                continue
            ys, xs = torch.where(m)
            sx, sy = W / pm.shape[-1], H / pm.shape[-2]
            tb = [float(xs.min())*sx, float(ys.min())*sy, float(xs.max())*sx, float(ys.max())*sy]
            refined.append([cls, conf, *tb])
            n_refined += 1
        if not refined:
            # SAM3 produced no mask -> keep original YOLO boxes (bounded downside)
            refined = dets
            n_dropped += 1
        parts = [f"{int(d[0])} {float(d[1]):.4f} {d[2]:.1f} {d[3]:.1f} {d[4]:.1f} {d[5]:.1f}"
                 for d in refined[:50]]
        out_rows.append({"image_id": iid, "PredictionString": " ".join(parts) if parts else NF})
        if n % 20 == 0:
            print(f"[sam3_refine] {n}/{len(df)} refined={n_refined} kept_orig={n_dropped}", flush=True)
            torch.cuda.empty_cache()
    out = Path(out_csv)
    pd.DataFrame(out_rows).to_csv(out, index=False)
    nf_n = sum(1 for r in out_rows if r["PredictionString"] == NF)
    print(f"[sam3_refine] done: {len(out_rows)-nf_n} finding, {nf_n} no-finding, "
          f"refined={n_refined} kept_orig={n_dropped} -> {out}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="SAM3 mask->tight-bbox refinement")
    ap.add_argument("--src", required=True, help="input submission CSV (YOLO boxes)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mask-thr", type=float, default=0.5)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    refine(args.src, args.out, args.limit, args.mask_thr, args.device)


if __name__ == "__main__":
    main()
