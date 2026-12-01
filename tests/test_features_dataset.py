"""GPU-free unit tests for the feature cache reusability layer.

Run:  python -m pytest tests/test_features_reuse.py -v

These tests assert the feature contract (shape/dtype/no-NaN/reshape), the
cache<->PNG alignment, and the FeatureStore loader contract. They do NOT
load torch or the RAD-DINO model, so they are fast and CI-safe.
"""
from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.data.features_dataset import (
    FEAT_DIM,
    NUM_PATCHES,
    PATCH_GRID,
    FeatureStore,
    ImageFeatures,
)


@pytest.fixture(scope="module")
def store() -> FeatureStore:
    if not _feat_present or not _png_present:
        pytest.skip("train feature cache/PNGs absent — run src.data.features --split train")
    return FeatureStore("train")


# Skip the cache<->PNG contract tests when the train cache is absent — they
# assert properties of real cached arrays. Without data they only IndexError.
# The two presence tests below still enforce the cache<->PNG *agreement*, but
# they skip rather than fail on a checkout with no local data at all (a clean
# clone has neither side; a half-built cache is the case worth alarming on).
_feat_present = bool(any((config.FEAT_DIR / "train").glob("*.npy")))
_png_present = bool(any((config.PNG_DIR / "train").glob("*.png")))
_test_feat_present = bool(any((config.FEAT_DIR / "test").glob("*.npy")))
_test_png_present = bool(any((config.PNG_DIR / "test").glob("*.png")))


@pytest.fixture(scope="module")
def one_positive_id(store: FeatureStore) -> str:
    pos = store.ids(positive_only=True)
    if not pos:
        pytest.skip("no positive train images in cache")
    return pos[0]


# -- feature contract -------------------------------------------------------
def test_feature_shape_dtype(one_positive_id: str) -> None:
    feat = np.load(config.feat_path("train", one_positive_id))
    assert feat.shape == (NUM_PATCHES, FEAT_DIM)          # (1369,768)
    assert feat.dtype == np.float16
    assert not np.isnan(feat).any()
    assert not np.isinf(feat).any()


def test_no_dead_dimensions(one_positive_id: str) -> None:
    """Every one of the 768 dims should carry variance (no collapsed dims)."""
    feat = np.load(config.feat_path("train", one_positive_id)).astype(np.float32)
    dim_std = feat.std(axis=0)
    assert int((dim_std < 1e-4).sum()) == 0


def test_spatial_reshape_roundtrip(one_positive_id: str) -> None:
    feat = np.load(config.feat_path("train", one_positive_id)).astype(np.float32)
    grid = feat.reshape(PATCH_GRID, PATCH_GRID, FEAT_DIM)
    assert grid.shape == (37, 37, 768)
    np.testing.assert_array_equal(grid.reshape(NUM_PATCHES, FEAT_DIM), feat)


# -- cache <-> PNG alignment ------------------------------------------------
def test_train_feature_ids_match_png_ids() -> None:
    if not _feat_present and not _png_present:
        pytest.skip("no local train data (neither PNG nor feature cache) — clean checkout")
    feat_ids = {p.stem for p in (config.FEAT_DIR / "train").glob("*.npy")}
    png_ids = {p.stem for p in (config.PNG_DIR / "train").glob("*.png")}
    # guard against empty==empty false-pass once either side has been built
    assert png_ids, "train PNGs missing — run src.data.preprocess --split train"
    assert feat_ids, "train feature cache empty - run src.data.features --split train"
    assert feat_ids == png_ids, "feature cache and PNG set disagree on train"


def test_test_feature_count_matches_png() -> None:
    if not _test_feat_present and not _test_png_present:
        pytest.skip("no local test data (neither PNG nor feature cache) — clean checkout")
    feat_n = sum(1 for _ in (config.FEAT_DIR / "test").glob("*.npy"))
    png_n = sum(1 for _ in (config.PNG_DIR / "test").glob("*.png"))
    assert feat_n == png_n == 3000


# -- FeatureStore loader contract ------------------------------------------
def test_store_get_aligned(store: FeatureStore, one_positive_id: str) -> None:
    f = store.get(one_positive_id)
    assert isinstance(f, ImageFeatures)
    assert f.image_id == one_positive_id
    assert f.feat.shape == (NUM_PATCHES, FEAT_DIM)
    assert f.boxes.shape[1] == 4
    assert f.any_finding == 1
    assert f.width > 0 and f.height > 0
    assert len(f.class_ids) == len(f.scores) == len(f.boxes)
    assert (f.boxes[:, 0] >= 0).all() and (f.boxes[:, 2] <= f.width).all()
    assert (f.boxes[:, 1] >= 0).all() and (f.boxes[:, 3] <= f.height).all()


def test_pooled_and_spatial_shapes(store: FeatureStore, one_positive_id: str) -> None:
    f = store.get(one_positive_id)
    assert f.pooled().shape == (FEAT_DIM,)
    assert f.pooled().dtype == np.float32
    assert f.spatial().shape == (PATCH_GRID, PATCH_GRID, FEAT_DIM)


def test_patch_in_box_mask_positive_for_positive_image(
    store: FeatureStore, one_positive_id: str
) -> None:
    f = store.get(one_positive_id)
    mask = f.patch_in_box_mask()
    assert mask.shape == (PATCH_GRID, PATCH_GRID)
    assert mask.dtype == bool
    assert mask.any(), "a positive image must have >=1 in-box patch"


def test_patch_in_box_mask_empty_for_no_finding(store: FeatureStore) -> None:
    neg_id = [i for i in store.ids() if store.get(i).any_finding == 0][0]
    assert not store.get(neg_id).patch_in_box_mask().any()


def test_pooled_matrix_shape(store: FeatureStore) -> None:
    ids = store.ids()[:8]
    X = store.pooled_matrix(ids)
    assert X.shape == (8, FEAT_DIM)
    assert X.dtype == np.float32


# -- synthetic mask sanity (no I/O) ----------------------------------------
def test_patch_in_box_mask_geometry() -> None:
    """A box covering the full frame should mark every patch in-box."""
    f = ImageFeatures(
        image_id="synthetic",
        feat=np.zeros((NUM_PATCHES, FEAT_DIM), np.float16),
        boxes=np.array([[0.0, 0.0, 1000.0, 1000.0]], np.float64),
        class_ids=np.array([0], np.int64),
        scores=np.array([1.0], np.float64),
        width=1000,
        height=1000,
        any_finding=1,
    )
    assert f.patch_in_box_mask().all()
