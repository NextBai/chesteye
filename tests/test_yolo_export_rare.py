"""Clean-checkout tests for src.detect.yolo_export.export_rare (R11-R17 set).

Run:  python -m pytest tests/test_yolo_export_rare.py -v

Like tests/test_yolo_export.py, these used to skip on any machine without the
Kaggle PNGs, so the rare/specialist finetune-export branch — the one that
feeds the `rare_finetune` and `aortic_specialist` sub-models — had zero CI
coverage. They now fabricate a synthetic `train.csv`, `image_meta.parquet`
and PNG tree under pytest's tmp dir and monkeypatch `src.config` onto them.
No licensed dataset is read; the WBF fusion runs for real (ensemble-boxes is
in requirements-test.txt) on fabricated boxes.

Behaviour locked here:

* only images carrying a **rare-radiologist** (R11-R17) box are exported, and
  a dominant-annotator (R8-R10) box can never reach a label file — the fixture
  gives every mixed image a class-12 box that *only* R8/R9 mark, so a missing
  `rad_id` filter shows up as class 12 in the labels;
* `class_id == 14` (No finding) rows produce no boxes;
* a rare image whose PNG is missing is counted as `skipped`, not exported;
* `classes=(...)` narrows to a specialist set and drops images left with no box;
* the rare set is tiny and carries a singleton class, so its split must stay
  random — a stratified split raises on it;
* split is image-disjoint, labels are normalized, images are hardlinks,
  `data.yaml` points at the rare root, and re-running is idempotent.

Note on the shipped numbers: `export_rare` keeps *every* image that a rare
radiologist boxed, including images that R8-R10 also read — it applies no
"rare-only" filter. The docstring's "248 rare-only images" is a property of
the real Kaggle split, not an invariant this code enforces, so nothing here
asserts that count.
"""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.detect import yolo_export as Y

_PNG_1PX = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

N_RARE_ONLY = 20            # rare00..rare19  -> annotated by R11/R12/R13 only
N_MIXED = 5                 # mix00..mix04    -> a rare rad AND R8/R9 read them
N_DOM_ONLY = 3              # dom00..dom02    -> must never be exported
DOM_ONLY_CLASS = 12         # Pneumothorax: marked by R8/R9 only, leak marker
BASE_CLASSES = (5, 7)       # every rare image carries these two fused boxes
SOLO_ID = "rare_solo"       # one image alone in its stratum -> forces a random split
VAL_FRAC = 0.2
RARE_IDS = [f"rare{i:02d}" for i in range(N_RARE_ONLY)] + \
           [f"mix{i:02d}" for i in range(N_MIXED)]
EXPORTED_IDS = set(RARE_IDS) | {SOLO_ID}


def _dims(i: int) -> tuple[int, int]:
    """Alternate portrait/landscape so w/h can never be interchanged silently."""
    return (1200, 1000) if i % 2 == 0 else (900, 1400)


def _rows(image_id: str, rad: str, cls: int, fx1: float, fy1: float,
          fx2: float, fy2: float, w: int, h: int) -> dict:
    """One train.csv row from fractional box corners."""
    return dict(image_id=image_id, rad_id=rad, class_id=cls,
                x_min=round(fx1 * w, 1), y_min=round(fy1 * h, 1),
                x_max=round(fx2 * w, 1), y_max=round(fy2 * h, 1))


def _make_workspace(root: Path) -> pd.DataFrame:
    """Write fake PNGs + a synthetic rare/dominant annotation table."""
    png_dir = root / "png" / "train"
    meta_dir = root / "meta"
    png_dir.mkdir(parents=True)
    meta_dir.mkdir(parents=True)

    rows: list[dict] = []
    meta_rows: list[dict] = []

    for i, iid in enumerate(RARE_IDS):
        w, h = _dims(i)
        (png_dir / f"{iid}.png").write_bytes(_PNG_1PX)
        meta_rows.append(dict(image_id=iid, split="train", width=w, height=h,
                              any_finding=True, n_boxes=2))
        # two rare readers agree (within a few %) on box A -> WBF merges them
        jitter = 0.02 * ((i % 3) - 1)
        rows.append(_rows(iid, "R11", BASE_CLASSES[0], 0.10, 0.15, 0.45, 0.60, w, h))
        rows.append(_rows(iid, "R12", BASE_CLASSES[0],
                          0.10 + jitter, 0.15, 0.45, 0.60 - jitter, w, h))
        rows.append(_rows(iid, "R13", BASE_CLASSES[1], 0.60, 0.25, 0.95, 0.80, w, h))
        # a third of the set also carries class 0, a third class 2, a third neither
        if i % 3 == 0:
            rows.append(_rows(iid, "R11", 0, 0.20, 0.70, 0.50, 0.95, w, h))
        elif i % 3 == 1:
            rows.append(_rows(iid, "R11", 2, 0.20, 0.70, 0.50, 0.95, w, h))
        # a rare reader who saw nothing abnormal must not create a box
        if i % 7 == 3:
            rows.append(dict(image_id=iid, rad_id="R14", class_id=config.NO_FINDING_ID,
                             x_min=None, y_min=None, x_max=None, y_max=None))

    for i in range(N_MIXED):                       # R8/R9 also read these images
        w, h = _dims(i)
        rows.append(_rows(f"mix{i:02d}", "R8", DOM_ONLY_CLASS, 0.05, 0.05, 0.25, 0.25, w, h))
        rows.append(_rows(f"mix{i:02d}", "R9", DOM_ONLY_CLASS, 0.05, 0.05, 0.25, 0.25, w, h))

    for i in range(N_DOM_ONLY):                    # never annotated by a rare rad
        w, h = _dims(i)
        (png_dir / f"dom{i:02d}.png").write_bytes(_PNG_1PX)
        meta_rows.append(dict(image_id=f"dom{i:02d}", split="train", width=w, height=h,
                              any_finding=True, n_boxes=1))
        for rad in ("R8", "R9", "R10"):
            rows.append(_rows(f"dom{i:02d}", rad, 0, 0.30, 0.30, 0.70, 0.70, w, h))

    # one image alone in its stratum (its lowest class is 13): a stratified split
    # of this set raises, which is exactly why export_rare passes stratify=False
    w, h = _dims(N_RARE_ONLY + N_MIXED)
    (png_dir / f"{SOLO_ID}.png").write_bytes(_PNG_1PX)
    meta_rows.append(dict(image_id=SOLO_ID, split="train", width=w, height=h,
                          any_finding=True, n_boxes=1))
    rows.append(_rows(SOLO_ID, "R15", 13, 0.30, 0.30, 0.70, 0.72, w, h))

    # rare box exists, PNG does not -> the writer's skipped counter
    rows.append(dict(image_id="rare_missing_png", rad_id="R11", class_id=BASE_CLASSES[0],
                     x_min=100.0, y_min=100.0, x_max=400.0, y_max=500.0))
    meta_rows.append(dict(image_id="rare_missing_png", split="train", width=1200,
                          height=1000, any_finding=True, n_boxes=1))

    # only a No-finding row from a rare reader -> no box -> not exported
    rows.append(dict(image_id="rare_no_box", rad_id="R11", class_id=config.NO_FINDING_ID,
                     x_min=None, y_min=None, x_max=None, y_max=None))
    (png_dir / "rare_no_box.png").write_bytes(_PNG_1PX)
    meta_rows.append(dict(image_id="rare_no_box", split="train", width=1200,
                          height=1000, any_finding=False, n_boxes=0))

    df = pd.DataFrame(rows)
    df.to_csv(root / "train.csv", index=False)
    pd.DataFrame(meta_rows).to_parquet(meta_dir / "image_meta.parquet", index=False)
    return df


@pytest.fixture(scope="module")
def rare(ws):
    """Run export_rare() once against the patched synthetic workspace."""
    report = Y.export_rare(val_frac=VAL_FRAC, out_name="yolo_rare")
    return {"report": report, "root": config.OUT / "yolo_rare"}


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    root = tmp_path_factory.mktemp("vinbig_rare_ws")
    df = _make_workspace(root)
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "PNG_DIR", root / "png")
    mp.setattr(config, "META_DIR", root / "meta")
    mp.setattr(config, "OUT", root / "out")
    mp.setattr(config, "TRAIN_CSV", root / "train.csv")
    yield {"root": root, "df": df}
    mp.undo()


def _exported_ids(root: Path) -> set[str]:
    ids = {p.stem for p in (root / "images" / "train").glob("*.png")}
    ids |= {p.stem for p in (root / "images" / "val").glob("*.png")}
    return ids


def _classes_in(root: Path) -> set[int]:
    seen: set[int] = set()
    for s in ("train", "val"):
        for lbl in (root / "labels" / s).glob("*.txt"):
            for line in lbl.read_text().splitlines():
                if line.strip():
                    seen.add(int(line.split()[0]))
    return seen


def test_only_rare_annotated_images_are_exported(rare: dict) -> None:
    """Rare-rad boxes in, dominant-only images out, No-finding rows contribute nothing."""
    got = _exported_ids(rare["root"])
    assert got == EXPORTED_IDS, f"exported set drift: missing {EXPORTED_IDS - got}, extra {got - EXPORTED_IDS}"
    assert not {f"dom{i:02d}" for i in range(N_DOM_ONLY)} & got
    assert "rare_no_box" not in got
    assert "rare_missing_png" not in got
    assert rare["report"]["skipped"] == 1, "missing-PNG rare image should be counted skipped"
    assert set(Y.RARE_RADS) == {f"R{i}" for i in range(11, 18)}


def test_dominant_boxes_never_reach_labels(rare: dict) -> None:
    """R8-R10 rows are filtered before fusion: their marker class must be absent."""
    seen = _classes_in(rare["root"])
    assert DOM_ONLY_CLASS not in seen, "dominant-only box leaked into rare labels"
    assert seen <= set(BASE_CLASSES) | {0, 2, 13}, f"unexpected class in rare labels: {seen}"


def test_split_is_disjoint_and_complete(rare: dict) -> None:
    root = rare["root"]
    train = {p.stem for p in (root / "images" / "train").glob("*.png")}
    val = {p.stem for p in (root / "images" / "val").glob("*.png")}
    assert train & val == set(), "train/val image leakage"
    assert train | val == EXPORTED_IDS
    assert rare["report"]["train"] == len(train)
    assert rare["report"]["val"] == len(val)
    assert rare["report"]["train"] + rare["report"]["val"] == len(EXPORTED_IDS)
    assert rare["report"]["val_frac"] == VAL_FRAC


def test_random_split_is_not_optional(rare: dict) -> None:
    """The rare set has a single-member stratum, so stratified splitting must not be used.

    `export_rare` passes ``stratify=False`` to the shared writer. This asserts the
    reason: with one image alone in a class, sklearn refuses a stratified split, and
    a future "consistency" refactor back to the stratified path would break here
    rather than in a training run.
    """
    labels = np.array([int(line.split()[0])
                       for s in ("train", "val")
                       for lbl in (rare["root"] / "labels" / s).glob("*.txt")
                       for line in lbl.read_text().splitlines() if line.strip()])
    ids = np.array([f"i{k}" for k in range(len(labels))])
    with pytest.raises(ValueError):
        Y._stratified_split(ids, labels, VAL_FRAC, stratify=True)
    tr, va = Y._stratified_split(ids, labels, VAL_FRAC, stratify=False)
    assert set(tr) & set(va) == set()
    assert set(tr) | set(va) == set(ids)
    assert list(labels).count(13) == 1, "fixture drift: SOLO_ID must be alone in class 13"


def test_label_rows_are_normalized_and_in_frame(rare: dict) -> None:
    """5 cols, legal class, and the box stays inside the image after normalizing."""
    n_rows = 0
    for s in ("train", "val"):
        for lbl in (rare["root"] / "labels" / s).glob("*.txt"):
            lines = [ln for ln in lbl.read_text().splitlines() if ln.strip()]
            assert lines, f"{lbl.name}: empty label file for an exported image"
            for line in lines:
                n_rows += 1
                parts = line.split()
                assert len(parts) == 5, f"{lbl.name}: expected 5 cols, got {len(parts)}"
                c = int(parts[0])
                assert 0 <= c < config.NUM_CLASSES, f"{lbl.name}: bad class {c}"
                cx, cy, bw, bh = map(float, parts[1:])
                assert 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0, f"{lbl.name}: bad size"
                assert 0.0 <= cx - bw / 2 and cx + bw / 2 <= 1.0, f"{lbl.name}: x out of frame"
                assert 0.0 <= cy - bh / 2 and cy + bh / 2 <= 1.0, f"{lbl.name}: y out of frame"
    assert n_rows == rare["report"]["boxes"]["train"] + rare["report"]["boxes"]["val"]


def test_hardlink_zero_copy_and_yaml(rare: dict) -> None:
    import yaml
    dst = next(iter(sorted((rare["root"] / "images" / "train").glob("*.png"))))
    src = config.png_path("train", dst.stem)
    assert dst.stat().st_ino == src.stat().st_ino, "hardlink broken (would double disk)"
    assert dst.stat().st_nlink >= 2
    y = yaml.safe_load((rare["root"] / "data.yaml").read_text())
    assert y["nc"] == config.NUM_CLASSES, "nc must stay 14 so class ids map at merge time"
    assert len(y["names"]) == config.NUM_CLASSES
    assert y["path"] == rare["root"].as_posix()
    assert y["train"].endswith("images/train") and y["val"].endswith("images/val")


def test_idempotent(rare: dict) -> None:
    before = {p.name: (p.read_bytes(), p.stat().st_ino)
              for p in (rare["root"] / "images" / "train").glob("*.png")}
    r2 = Y.export_rare(val_frac=VAL_FRAC, out_name="yolo_rare")
    assert r2["train"] == rare["report"]["train"]
    assert r2["val"] == rare["report"]["val"]
    assert r2["boxes"] == rare["report"]["boxes"]
    assert r2["skipped"] == rare["report"]["skipped"]
    after = {p.name: (p.read_bytes(), p.stat().st_ino)
             for p in (rare["root"] / "images" / "train").glob("*.png")}
    assert after == before, "re-export replaced or added image files"


def test_specialist_class_filter_drops_other_classes(rare: dict) -> None:
    """`--specialist 0` narrows to class-0 boxes and drops images left with none."""
    r = Y.export_rare(val_frac=VAL_FRAC, out_name="yolo_specialist", classes=(0,))
    root = config.OUT / "yolo_specialist"
    assert _classes_in(root) == {0}, "specialist set must carry only the requested class"
    expected = {iid for k, iid in enumerate(RARE_IDS) if k % 3 == 0}
    assert _exported_ids(root) == expected, "images without a class-0 box must be dropped"
    assert r["boxes"]["train"] + r["boxes"]["val"] == len(expected)
    assert r["specialist_classes"] == [0]
    assert sorted(r["rare_rads"]) == sorted(Y.RARE_RADS)
