"""YOLO26 fine-tune for VinBigData CXR detection.

Pure-CNN detector, orthogonal to the ViT family (DEIMv2/DINOv3) — the
heterogeneous-ensemble second model. STAL + Progressive Loss + MuSGD
are YOLO26-default (no flags). sm_120 is trivially safe (standard CNN
ops, no FA4/xformers/MSDeformAttn).

Capabilities:
  - Rare-annotator finetune — --weights best.pt --data data/yolo_rare/data.yaml
    (short epochs, low lr0; R11-17 box-size drift). PROVEN: the rare_finetune
    run is part of the breakthrough chain (private +0.008).
  - FrozenBN — --frozen-bn freezes ALL BatchNorm2d running stats. Used by the
    rare finetune above. WARNING: imgsz1280+FrozenBN is PROVEN HARMFUL (LB
    0.180 vs 0.205 baseline — freezing ImageNet BN stats blocks CXR adaptation
    at higher resolution); do NOT combine --frozen-bn with --imgsz 1280.
  - multi_scale — --multi-scale 0.25 (resolution variance; unverified).

Inputs (from src/detect/yolo_export.py):
    data/yolo/data.yaml  (path/train/val/nc=14/names)        [main set]
    data/yolo_rare/data.yaml                                 [R11-17 finetune]
    data/yolo/images|labels/{train,val}  + yolo_rare equivalents

Output:
    runs/detect/vinbig/<name>/  (weights best.pt + train metrics)

Usage:
    # main detector (from pretrained)
    python -m src.detect.yolo_train                   # yolo26l, imgsz 1024
    # rare-annotator finetune — short, low LR, FrozenBN keeps CXR-adapted stats
    python -m src.detect.yolo_train --weights runs/detect/vinbig/yolo26l_imgsz1024/weights/best.pt \
        --data data/yolo_rare/data.yaml --epochs 8 --lr0 0.002 --frozen-bn --name rare_finetune
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .. import config

DATA_YAML: Path = config.OUT / "yolo" / "data.yaml"


def _freeze_bn_cb(trainer) -> None:
    """on_train_batch_start callback: set ALL BatchNorm2d to eval (freeze
    running stats) every batch.

    Ultralytics' built-in ``_model_train`` only freezes BN for ``freeze``d
    layers; this freezes the WHOLE net. At imgsz1280 batch=4 the per-batch BN
    stats are noisier than the pretrained (already CXR-adapted) running stats,
    so updating them hurts (arXiv:1803.08494). ``_model_train`` runs once per
    epoch; this fires each batch after it, so BN stays frozen across the epoch.
    """
    import torch.nn as nn

    model = trainer.model
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()


def train(model: str = "l", imgsz: int = 1024, epochs: int = 60,
          device: int = 0, project: str = "vinbig",
          name: str | None = None, batch: int | None = None,
          weights: str | None = None, frozen_bn: bool = False,
          multi_scale: float = 0.0, data_yaml: Path | str | None = None,
          lr0: float | None = None, nbs: int | None = None,
          fuse: bool = False, seed: int = 42) -> None:
    from ultralytics import YOLO

    data_yaml = Path(data_yaml) if data_yaml else DATA_YAML
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"{data_yaml} missing — run `python -m src.detect.yolo_export [--rare]` first")

    # batch scales with imgsz on 32GB: 1024->8 (29G proven), 1280->4 (~22G,
    # 1.56x FLOPs of 1024). AutoBatch probe OOMs at imgsz1024+yolo26l so we
    # fix the int ourselves.
    if batch is None:
        batch = 8 if imgsz <= 1024 else 4
    # nbs (nominal batch size) = gradient accumulation target. At imgsz1280
    # batch=4, the small physical batch makes BatchNorm2d running stats noisy
    # (this was the confound in the refuted imgsz1280+FrozenBN=0.180 test:
    # commit dea2d4d admits it was judged on an inflated 1.9x metric, and the
    # batch8->4 shrink from OOM was an uncontrolled BN-noise variable). Setting
    # nbs=16 makes ultralytics accumulate grads over 4 micro-batches, giving an
    # effective batch of 16 — stabilising BN without freezing it (frozen BN at
    # 1280 is separately proven harmful). This re-tests the 1280 branch with the
    # BN-noise variable controlled, so the resolution verdict stands on its own.
    if nbs is not None and nbs > batch:
        accum = max(1, nbs // batch)
        print(f"[yolo_train] nbs={nbs} batch={batch} -> grad-accumulate x{accum} "
              f"(effective batch {batch*accum})", flush=True)
    # weights=None -> pretrained yolo26{model}.pt (auto-download); else finetune
    weight_src = weights if weights else f"yolo26{model}.pt"
    name = name or f"yolo26{model}_imgsz{imgsz}"
    print(f"[yolo_train] {weight_src} imgsz={imgsz} epochs={epochs} "
          f"batch={batch} device={device} multi_scale={multi_scale} "
          f"frozen_bn={frozen_bn} nbs={nbs} data={data_yaml}", flush=True)

    yolo = YOLO(weight_src)
    if frozen_bn:
        yolo.add_callback("on_train_batch_start", _freeze_bn_cb)
        print("[yolo_train] FrozenBN: all BatchNorm2d running stats frozen "
              "(pretrained stats kept)", flush=True)

    # bf16 via half; RTX 5090 Blackwell-native. Fixed batch (AutoBatch probe
    # OOMs at imgsz1024+yolo26l). expandable_segments reduces fragmentation.
    #
    # Augmentation policy (CXR-tuned, verified against ultralytics defaults
    # + medical-imaging practice — not memory):
    #   - hsv_h/s/v = 0: CXR is grayscale (3ch-copy of MONOCHROME), so hue/
    #     saturation/value jitter is meaningless noise. Disable all three.
    #   - flipud = 0 (default): vertical flip violates anatomy (apex↔base).
    #   - fliplr = 0.5 (default): lungs are left-right symmetric → keep.
    #   - mosaic/scale/translate (default-on): mimic positioning/magnification/
    #     FOV variation — clinically valid, keep.
    #   - copy_paste = 0.1: VERIFIED NO-OP on bbox-only export — ultralytics
    #     CopyPaste returns labels unchanged when instances.segments is empty
    #     (yolo_export writes no masks). Activates only after SAM3 instance
    #     masks are generated (deferred GPU task). Kept so the flag is live
    #     the moment masks land.
    train_kwargs: dict = dict(
        data=str(data_yaml),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,            # int (8 @1024, 4 @1280); AutoBatch probe OOMs
        device=device,
        half=True,            # bf16-friendly AMP; Blackwell-native
        project=project,
        name=name,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,  # grayscale: color jitter is noise
        copy_paste=0.1,                 # NO-OP until SAM3 masks land (see above)
        cls_pw=0.5,                     # partial inverse-freq class weighting
                                        # (box-level 31.6x imbalance: Pneumothorax
                                        #  133 vs Pleural thickening 4202; full=1.0
                                        #  overfits rare classes, 0.5 is the stable
                                        #  middle per arXiv:2403.07113)
        multi_scale=multi_scale,        # 0.0=off; 0.25 -> imgsz up to 1.25x (unverified)
        patience=15,          # early stop if val mAP stalls
        seed=seed,  # 42 preserves baseline split; alt seed for WBF heterogeneity
        workers=8,            # Ultra 9 285 24-core; NVMe-backed
        cache=False,          # 179 GB PNG — do not RAM/disk-cache
        verbose=True,
    )
    if nbs is not None:
        train_kwargs["nbs"] = nbs   # nominal batch -> grad accumulation
    if lr0 is not None:
        train_kwargs["lr0"] = lr0   # finetune: lower than default 0.01

    # Path B: fuse frozen RAD-DINO into P5/32 via RadDinoTrainer (residual-add,
    # gamma=0 init). Must be set after train_kwargs exists. Must finetune from a
    # trained best.pt (gamma=0 => starts as that exact baseline).
    if fuse:
        from .raddino_fuse import RadDinoTrainer, _freeze_raddino_cb
        yolo.add_callback("on_train_batch_start", _freeze_raddino_cb)
        train_kwargs["trainer"] = RadDinoTrainer
        print("[yolo_train] FUSE: RadDinoTrainer injected (frozen RAD-DINO -> P5/32 "
              "residual, gamma=0 init = baseline)", flush=True)

    yolo.train(**train_kwargs)
    print(f"[yolo_train] done -> {project}/{name}/weights/best.pt", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO26 fine-tune on VinBigData")
    ap.add_argument("--model", choices=["n", "s", "m", "l", "x"], default="l")
    ap.add_argument("--imgsz", type=int, default=1024,
                    help="train resolution; higher = better small objects")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--batch", type=int, default=None,
                    help="override batch (default 8 @1024, 4 @1280)")
    ap.add_argument("--project", default="vinbig")
    ap.add_argument("--name", default=None)
    ap.add_argument("--weights", default=None,
                    help="finetune from a .pt (default: pretrained yolo26{model}.pt)")
    ap.add_argument("--data", default=None,
                    help="data.yaml override (e.g. data/yolo_rare/data.yaml for rare finetune)")
    ap.add_argument("--frozen-bn", action="store_true",
                    help="freeze ALL BatchNorm2d running stats (rare finetune; NOT with --imgsz 1280)")
    ap.add_argument("--multi-scale", type=float, default=0.0,
                    help="resolution multi-scale factor (0.25 -> imgsz up to 1.25x; unverified)")
    ap.add_argument("--lr0", type=float, default=None,
                    help="override initial LR (finetune: use ~0.002)")
    ap.add_argument("--nbs", type=int, default=None,
                    help="nominal batch size for grad accumulation (imgsz1280: use 16 to stabilise BN)")
    ap.add_argument("--fuse", action="store_true",
                    help="path B: fuse frozen RAD-DINO into P5/32 (RadDinoTrainer). "
                         "Requires --weights <best.pt> to finetune from (gamma=0=baseline).")
    ap.add_argument("--seed", type=int, default=42,
                    help="training seed (42=baseline split; alt seed for WBF heterogeneity)")
    args = ap.parse_args()
    train(args.model, args.imgsz, args.epochs, args.device, args.project,
          args.name, args.batch, args.weights, args.frozen_bn,
          args.multi_scale, args.data, args.lr0, args.nbs, args.fuse, args.seed)


if __name__ == "__main__":
    main()
