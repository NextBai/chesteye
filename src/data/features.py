"""RAD-DINO frozen feature extraction (GPU, bf16, resumable).

Caches the per-image RAD-DINO patch-token features so the downstream
two-stage detector can reuse a frozen backbone without recomputing it
every epoch.

Output per image: ``data/features/{split}/{image_id}.npy``
    array shape (1369, 768) dtype float16
    = patch tokens (37x37 grid) of RAD-DINO's last_hidden_state.
The CLS token (index 0) is dropped; callers that want it can re-run.

Usage:
    python -m src.data.features                # all splits
    python -m src.data.features --split train --batch 32 --limit 50
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import AutoModel

from .. import config

# CPU-side PIL decode + HF processor resize dominates when GPU is starved.
# Both release the GIL for the heavy C work, so a thread pool keeps the
# GPU fed without extra processes. Tune to physical cores.
LOAD_WORKERS_DEFAULT: int = 12

# RAD-DINO image transform params — single source of truth in config; the
# module-level aliases keep probe_features' F.RADDINO_MEAN/STD reads working.
RADDINO_INPUT_SIZE: int = config.RADDINO_INPUT_SIZE
RADDINO_MEAN: float = config.RADDINO_MEAN
RADDINO_STD: float = config.RADDINO_STD


def load_one(png_path: Path) -> np.ndarray:
    """Fast cv2 decode + resize + center-crop -> (518,518,3) uint8 RGB.

    Public cross-package contract: consumed by probe_features (518px fast path).
    """
    img = cv2.imread(str(png_path), cv2.IMREAD_COLOR)  # BGR
    if img is None:
        raise FileNotFoundError(f"unreadable PNG: {png_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = RADDINO_INPUT_SIZE / float(min(h, w))
    nh, nw = int(round(h * scale)), int(round(w * scale))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC)
    top = (nh - RADDINO_INPUT_SIZE) // 2
    left = (nw - RADDINO_INPUT_SIZE) // 2
    return img[top : top + RADDINO_INPUT_SIZE, left : left + RADDINO_INPUT_SIZE]


def _load_batch(pool: ThreadPoolExecutor, split: str, chunk: list[str]) -> np.ndarray:
    paths = [config.png_path(split, iid) for iid in chunk]
    results = list(pool.map(load_one, paths))
    return np.stack(results, axis=0)  # (B,518,518,3) uint8


def _list_done(split: str) -> set[str]:
    d = config.FEAT_DIR / split
    if not d.exists():
        return set()
    return {p.stem for p in d.glob("*.npy")}


def _png_ids(split: str) -> list[str]:
    d = config.PNG_DIR / split
    return sorted(p.stem for p in d.glob("*.png"))


@torch.inference_mode()
def run_split(split: str, batch: int, limit: int | None, load_workers: int) -> None:
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")

    print(f"[features:{split}] loading {config.RADDINO_MODEL} ...", flush=True)
    model = AutoModel.from_pretrained(config.RADDINO_MODEL).to(device).eval()
    model = model.to(torch.bfloat16)
    out_dir = config.FEAT_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)

    done_ids = _list_done(split)
    ids = [i for i in _png_ids(split) if i not in done_ids]
    if limit:
        ids = ids[:limit]
    print(f"[features:{split}] {len(ids)} pending (skipped {len(done_ids)} done)", flush=True)
    if not ids:
        return

    mean = torch.tensor(RADDINO_MEAN, device=device, dtype=torch.float32)
    std = torch.tensor(RADDINO_STD, device=device, dtype=torch.float32)

    pool = ThreadPoolExecutor(max_workers=load_workers)
    with pool:
        # double-buffer prefetch: load batch N+1 on CPU threads while
        # batch N runs on the GPU.
        batches = [ids[i : i + batch] for i in range(0, len(ids), batch)]
        fut = pool.submit(_load_batch, pool, split, batches[0])
        t0 = time.time()
        n = 0
        for bi, chunk in enumerate(batches):
            arr = fut.result()  # (B,518,518,3) uint8
            if bi + 1 < len(batches):
                fut = pool.submit(_load_batch, pool, split, batches[bi + 1])
            pixels = torch.from_numpy(arr).to(device)  # uint8
            pixels = pixels.permute(0, 3, 1, 2).contiguous().float()  # (B,3,518,518)
            pixels = (pixels / 255.0 - mean) / std
            pixels = pixels.to(torch.bfloat16)
            out = model(pixel_values=pixels)
            feats = out.last_hidden_state[:, 1:, :].to(torch.float16).cpu().numpy()
            for iid, f in zip(chunk, feats):
                np.save(out_dir / f"{iid}.npy", f)
            n += len(chunk)
            dt = time.time() - t0
            rate = n / dt if dt else 0
            eta = (len(ids) - n) / rate if rate else 0
            print(
                f"[features:{split}] {n}/{len(ids)} {rate:.1f} img/s eta={eta:.0f}s "
                f"shape={feats.shape[1:]}",
                flush=True,
            )
    print(f"[features:{split}] done ({n} cached)")


def main() -> None:
    ap = argparse.ArgumentParser(description="RAD-DINO frozen feature cache")
    ap.add_argument("--split", choices=["train", "test", "all"], default="all")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--loaders", type=int, default=LOAD_WORKERS_DEFAULT,
                    help="thread pool size for CPU-side image loading")
    args = ap.parse_args()

    splits = ["train", "test"] if args.split == "all" else [args.split]
    for s in splits:
        run_split(s, args.batch, args.limit, args.loaders)


if __name__ == "__main__":
    main()
