"""DICOM decoding + normalization for VinBigData CXR.

Pipeline (grounded in 2026-06-24 real-tag sampling, not memory):
    pydicom.dcmread -> pixel_array (uint16)
    -> apply_voi_lut          (VOI window; no-op-ish here but kept for safety)
    -> invert if MONOCHROME1  (mixed MONOCHROME1/2 in this dataset)
    -> percentile clip 1-99%
    -> scale to uint8 0-255
    -> CLAHE (modest)
    -> stack to 3-channel RGB

Returns the normalized RGB array at native resolution plus the native
grayscale shape so callers can scale bounding boxes consistently.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pydicom
from pydicom.pixels import apply_voi_lut

from .. import config


def _to_monochrome2(arr: np.ndarray, ds: pydicom.Dataset) -> np.ndarray:
    """Unify photometric interpretation: MONOCHROME1 -> inverted."""
    photo = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    if photo == "MONOCHROME1":
        arr = arr.max() - arr
    return arr


def load_dicom_normalized(
    path: str | Path,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Decode a DICOM into a normalized uint8 RGB array.

    Returns
    -------
    rgb : np.ndarray  shape (H, W, 3) dtype uint8
    (H, W) : native pixel shape (for box scaling)
    """
    ds = pydicom.dcmread(str(path))
    pixel = ds.pixel_array.astype(np.float64)

    # modality LUT is a no-op for this dataset (slope=1, intercept=0) but
    # apply_voi_lut handles the VOI window correctly when present.
    pixel = apply_voi_lut(pixel, ds)
    pixel = _to_monochrome2(pixel, ds)

    lo, hi = np.percentile(pixel, [config.CLIP_LOW_PCT, config.CLIP_HIGH_PCT])
    if hi <= lo:  # degenerate flat image
        hi = lo + 1.0
    pixel = np.clip(pixel, lo, hi)
    pixel = ((pixel - lo) / (hi - lo) * 255.0).astype(np.uint8)

    clahe = cv2.createCLAHE(
        clipLimit=config.CLAHE_CLIP_LIMIT, tileGridSize=config.CLAHE_TILE_GRID
    )
    pixel = clahe.apply(pixel)

    rgb = np.stack([pixel, pixel, pixel], axis=-1)  # (H, W, 3)
    return rgb, (int(ds.Rows), int(ds.Columns))


def read_dicom_shape(path: str | Path) -> tuple[int, int]:
    """Fast (H, W) read without loading pixel data — for annotation scaling."""
    ds = pydicom.dcmread(str(path), stop_before_pixels=True)
    return int(ds.Rows), int(ds.Columns)


def save_png(rgb: np.ndarray, out_path: str | Path) -> None:
    """Lossless PNG write of an (H, W, 3) uint8 array."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # cv2 expects BGR; our array is RGB order but channels are identical,
    # so order is irrelevant here. Use cv2 for fast PNG encode.
    cv2.imwrite(str(out_path), rgb)
