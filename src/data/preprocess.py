"""Offline DICOM -> normalized PNG conversion (multiprocess, resumable).

Usage:
    python -m src.data.preprocess                # all splits
    python -m src.data.preprocess --split train  # one split
    python -m src.data.preprocess --workers 8 --limit 50  # smoke test

PNGs are written at native resolution (lossless) so downstream stages
(detector training, RAD-DINO features) can downsample as needed without
re-decoding DICOM. Existing PNGs are skipped, making this idempotent and
safe to re-run inside the Ralph loop.
"""
from __future__ import annotations

import argparse
import os
import time
from multiprocessing import Pool

from .. import config
from .dicom_io import load_dicom_normalized, save_png


def _list_image_ids(split: str) -> list[str]:
    dcm_dir = config.TRAIN_DCM_DIR if split == "train" else config.TEST_DCM_DIR
    return sorted(p.stem for p in dcm_dir.glob("*.dicom"))


def _convert_one(args: tuple[str, str]) -> str:
    split, image_id = args
    out = config.png_path(split, image_id)
    if out.exists():
        return "skip"
    src = config.dicom_path(split, image_id)
    rgb, _hw = load_dicom_normalized(src)
    save_png(rgb, out)
    return "ok"


def run_split(split: str, workers: int, limit: int | None) -> None:
    image_ids = _list_image_ids(split)
    if limit:
        image_ids = image_ids[:limit]
    config.PNG_DIR.joinpath(split).mkdir(parents=True, exist_ok=True)

    args = [(split, iid) for iid in image_ids]
    t0 = time.time()
    done = ok = skip = 0
    with Pool(workers) as pool:
        for res in pool.imap_unordered(_convert_one, args, chunksize=4):
            done += 1
            if res == "ok":
                ok += 1
            else:
                skip += 1
            if done % 200 == 0 or done == len(args):
                dt = time.time() - t0
                rate = done / dt if dt else 0
                eta = (len(args) - done) / rate if rate else 0
                print(
                    f"[preprocess:{split}] {done}/{len(args)} "
                    f"(ok={ok} skip={skip}) {rate:.1f} img/s eta={eta:.0f}s",
                    flush=True,
                )
    print(f"[preprocess:{split}] done ok={ok} skip={skip}")


def main() -> None:
    ap = argparse.ArgumentParser(description="DICOM -> normalized PNG")
    ap.add_argument("--split", choices=["train", "test", "all"], default="all")
    ap.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 2))
    ap.add_argument("--limit", type=int, default=None, help="cap per split (smoke test)")
    args = ap.parse_args()

    splits = ["train", "test"] if args.split == "all" else [args.split]
    for s in splits:
        run_split(s, args.workers, args.limit)


if __name__ == "__main__":
    main()
