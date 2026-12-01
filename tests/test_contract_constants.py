"""常數契約：把 `docs/architecture.md` §5 那張表釘在程式碼上。

為什麼存在：本倉所有的 LB 數字都是特定常數下的產物。`WBF_IOU_THR`、`SEED`、
RAD-DINO 的解析度與正規化參數、稀有標註者清單——其中任何一個被改動而文件沒
跟隨，讀者照文件重跑就會拿到不同的分數，而且看不出差異從哪來。這張表本身
會過期，所以由本測試每條對照一次原始碼：改常數→紅燈→被迫同時改文件。

讀法多數走 AST（`_contract.module_constants`／`cli_defaults`），刻意不 import
torch 相依的模組；只有純 pandas 的 `yolo_export` 直接 import。
"""
from __future__ import annotations

import re

from _contract import cli_defaults, module_constants, read_text
from src import config
from src.detect.prediction_string import NO_FINDING_ROW, PREDICTION_COLS

EXPORT = "src/detect/yolo_export.py"
INFER = "src/detect/yolo_infer.py"
ENSEMBLE = "src/detect/wbf_ensemble.py"
RERANK = "src/detect/rerank.py"
STAGE1 = "src/detect/stage1_classifier.py"
MERGE = "src/detect/specialist_merge.py"


def test_label_space_is_14_classes_plus_placeholder() -> None:
    assert config.NUM_CLASSES == 14
    assert config.NO_FINDING_ID == 14
    assert len(config.CLASS_NAMES) == config.NUM_CLASSES + 1
    assert config.CLASS_NAMES[config.NO_FINDING_ID] == "No finding"


def test_seeds_diverge_on_purpose() -> None:
    """`config.SEED=0`、`yolo_export.SEED=42`——公開的 80/20 切分誕生於 42。

    這不是筆誤：改 42 會重新切分，下游每個 LB 數字都失效，所以兩邊都被鎖。
    """
    assert config.SEED == 0
    assert module_constants(EXPORT)["SEED"] == 42
    assert module_constants(EXPORT)["SEED"] != config.SEED


def test_rare_rads_are_exactly_r11_through_r17() -> None:
    src = read_text(EXPORT)
    m = re.search(r"RARE_RADS[^=]*=\s*frozenset\(f\"R\{i\}\"\s+for\s+i\s+in\s+range\((\d+),\s*(\d+)\)\)", src)
    assert m, "RARE_RADS 的定義方式改變，本測試的正則需同步更新"
    lo, hi = int(m.group(1)), int(m.group(2))
    assert (lo, hi) == (11, 18), f"稀有標註者範圍變成 R{lo}–R{hi - 1}，文件 §5 寫的是 R11–R17"


def test_wbf_constants_match_the_documented_roles() -> None:
    """0.55 是 GT 端（多醫師融合）的預設；FINAL 提交端用 CLI 覆寫成 0.25。

    兩個數字屬於兩個階段，混用會同時讓文件與結果錯位，所以這裡把「程式碼預設
    值」與「FINAL 實際帶的旗標」分開鎖。
    """
    assert config.WBF_IOU_THR == 0.55
    assert config.WBF_SKIP_BOX_THR == 0.0
    assert cli_defaults(ENSEMBLE)["--iou"] == 0.55
    assert cli_defaults(ENSEMBLE)["--conf-skip"] == 0.0
    assert "--iou 0.25" in read_text("docs/reproduction.md")
    assert "--iou 0.25" in read_text("models/README.md")


def test_raddino_constants_are_the_verified_values() -> None:
    """518／0.5307／0.2583 與 37²＋1 是 2026-06-24 由 AutoImageProcessor 實查的值。"""
    assert config.RADDINO_MODEL == "microsoft/rad-dino"
    assert config.RADDINO_FEAT_DIM == 768
    assert config.RADDINO_PATCH_GRID == 37
    assert config.RADDINO_NUM_PATCHES == config.RADDINO_PATCH_GRID ** 2 == 1369
    assert config.RADDINO_SEQ_LEN == config.RADDINO_NUM_PATCHES + 1 == 1370
    assert config.RADDINO_INPUT_SIZE == 518
    assert (config.RADDINO_MEAN, config.RADDINO_STD) == (0.5307, 0.2583)


def test_normalisation_constants() -> None:
    assert (config.CLIP_LOW_PCT, config.CLIP_HIGH_PCT) == (1.0, 99.0)
    assert config.CLAHE_CLIP_LIMIT == 2.0
    assert config.CLAHE_TILE_GRID == (8, 8)


def test_prediction_string_contract_is_six_columns() -> None:
    assert PREDICTION_COLS == 6
    assert NO_FINDING_ROW == f"{config.NO_FINDING_ID} 1 0 0 1 1" == "14 1 0 0 1 1"


def test_inference_defaults_are_the_documented_ones() -> None:
    """`docs/INFER.md` 的參數表與 argparse 必須逐項相同。"""
    d = cli_defaults(INFER)
    assert d["--conf"] == 0.2
    assert d["--iou"] == 0.5
    assert d["--imgsz"] == 1024
    assert d["--max-det"] == 50
    assert d["--end2end"] is True
    assert d["--augment"] == "flag"
    assert d["--no-gate"] == "flag"
    doc = read_text("docs/INFER.md")
    for token in ("| `--conf` | 0.2", "| `--iou` | 0.5", "| `--imgsz` | 1024"):
        assert token in doc, f"docs/INFER.md 的參數表與程式碼預設值不同了：{token}"


def test_rerank_alpha_and_stage1_threshold_default() -> None:
    assert cli_defaults(RERANK)["--alpha"] == 0.1
    s1 = module_constants(STAGE1)
    assert s1["THRESHOLD_F1"] == "f1"
    assert s1["THRESHOLD_RECALL95"] == "recall95"
    src = read_text(STAGE1)
    assert "default=THRESHOLD_F1" in src, "--threshold 的預設不再是 f1，文件 §5 需同步"
    assert module_constants(MERGE)["REPLACE_CLASS"] == 0


def test_splits_are_train_and_test_only() -> None:
    """本倉沒有第三個切分：test 端 GT 不公開，val 由 train 內部的 80/20 產生。"""
    assert config.SPLITS == ("train", "test")
