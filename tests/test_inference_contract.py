"""推論鏈契約：提交檔那支腳本的三條「改了就會掉分」的約束。

這裡只測 CPU 上測得到的部分，並刻意用 subprocess／來源層斷言避開 ultralytics：

1. **torch-free 可匯入**——`docs/PROJECT_STRUCTURE.md` §1 那條架構約束。若在
   `src/detect/*.py` 的模組層 import torch，整個 CPU 測試套件與 CI 就壞了。
2. **單一來源的佔位列**——`prediction_string.py` 抽出來的理由：6 欄契約與
   `14 1 0 0 1 1` 曾在 6 處重複，任何一處漂移都會讓 Kaggle 判 0 分。
3. **Stage-1 gate 快取的指紋失效機制**——`yolo_infer._load_stage1_test_gate()`
   必須在 threshold 模式改變後重新產生閘門，否則重訓過的 Stage 1 會靜默沿用
   舊 gate（`docs/negative-results.md` §10 那條慣例的可執行版本）。

YOLO 實際推理（含 `--augment` 與 end2end 頭互斥）需要權重與 GPU，屬
`@pytest.mark.gpu` 那一類工作；這裡不偽裝能跑，改用來源斷言守住那個分支存在，
執行面的覆核留在 docs/reproduction.md 的指令裡。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

# Only the Stage-1 gate-cache tests touch parquet; the rest of this file is
# stdlib + the repo's own modules. requirements-test.txt installs pyarrow so CI
# runs these too — the skip is a safety net for a bare numpy/pandas checkout.
pytest.importorskip("pyarrow", reason="gate cache is a parquet file")

from _contract import REPO_ROOT, code_string_literals, func_source, read_text  # noqa: E402
from src import config  # noqa: E402
from src.detect import yolo_infer  # noqa: E402
from src.detect.prediction_string import NO_FINDING_ROW  # noqa: E402
from src.detect import rerank, specialist_merge  # noqa: E402

PLACEHOLDER = "14 1 0 0 1 1"


def test_detect_package_imports_without_torch() -> None:
    """全新直譯器只裝 numpy＋pandas 時，`src.detect` 的每個模組都要能 import。"""
    mods = ["src.detect.yolo_infer", "src.detect.rerank", "src.detect.wbf_ensemble",
            "src.detect.prediction_string", "src.detect.specialist_merge"]
    code = ("import sys\n"
            "import importlib\n"
            f"for m in {mods!r}:\n    importlib.import_module(m)\n"
            "print('torch' in sys.modules)\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, f"import 失敗：\n{r.stderr[-800:]}"
    assert r.stdout.strip().endswith("False"), "src.detect 在模組層拉進了 torch，CI 會需要 CUDA 堆"


def test_no_finding_placeholder_has_a_single_source() -> None:
    """下游每個模組都必須「引用」同一個字串物件，而不是在**程式碼**裡重打一遍。

    註解與 docstring 裡重述 `14 1 0 0 1 1` 沒問題（讀者需要看到實際字串），
    所以這裡看的是 AST 的字串常數，不是整份文字。
    """
    for mod in (yolo_infer, rerank, specialist_merge):
        assert getattr(mod, "NO_FINDING_ROW") is NO_FINDING_ROW, mod.__name__
    for rel in ("src/detect/yolo_infer.py", "src/detect/rerank.py",
                "src/detect/specialist_merge.py", "src/detect/wbf_ensemble.py",
                "src/detect/stage1_classifier.py"):
        assert all(PLACEHOLDER not in lit for lit in code_string_literals(rel)), \
            f"{rel} 在程式碼裡字面重寫了佔位列，繞過了單一定義來源"
        assert not re.search(r"^NO_FINDING_ROW\s*[=:]", read_text(rel), re.M), \
            f"{rel} 重新定義了 NO_FINDING_ROW"


def test_gate_cache_is_reused_only_when_fingerprint_matches(tmp_path: Path, monkeypatch) -> None:
    meta = tmp_path / "meta"
    meta.mkdir()
    monkeypatch.setattr(config, "META_DIR", meta)
    (meta / "stage1_threshold.json").write_text(json.dumps({"mode": "recall95", "threshold": 0.1232}))
    pd.DataFrame({"image_id": ["a", "b"], "pred": [1, 0]}).to_parquet(meta / "stage1_test.parquet")
    (meta / "stage1_test_cache_meta.json").write_text(json.dumps({"mode": "recall95", "threshold": 0.1232}))

    def boom(*a, **k):  # pragma: no cover - 命中快取時不該被呼叫
        raise AssertionError("快取有效卻仍重新產生 gate")

    monkeypatch.setattr(yolo_infer, "load_stage1", boom)
    assert yolo_infer._load_stage1_test_gate() == {"a": 1, "b": 0}


def test_gate_cache_regenerates_when_threshold_mode_changes(tmp_path: Path, monkeypatch) -> None:
    meta = tmp_path / "meta"
    meta.mkdir()
    monkeypatch.setattr(config, "META_DIR", meta)
    (meta / "stage1_threshold.json").write_text(json.dumps({"mode": "f1", "threshold": 0.44}))
    pd.DataFrame({"image_id": ["a", "b"], "pred": [1, 0]}).to_parquet(meta / "stage1_test.parquet")
    (meta / "stage1_test_cache_meta.json").write_text(json.dumps({"mode": "recall95", "threshold": 0.1232}))

    calls: list[str] = []

    def fake_load_stage1():
        calls.append("load_stage1")
        return object(), 0.44

    def fake_predict_test(model, threshold):
        calls.append("predict_test")
        return pd.DataFrame({"image_id": ["a", "b"], "pred": [0, 0]})

    monkeypatch.setattr(yolo_infer, "load_stage1", fake_load_stage1)
    monkeypatch.setattr("src.detect.stage1_classifier.predict_test", fake_predict_test)

    got = yolo_infer._load_stage1_test_gate()
    assert calls == ["load_stage1", "predict_test"], "指紋不符時應重新產生 gate"
    assert got == {"a": 0, "b": 0}
    # 重算後必須把新指紋寫回，否則每次都重跑整條 Stage-1 推論
    assert json.loads((meta / "stage1_test_cache_meta.json").read_text()) == {"mode": "f1", "threshold": 0.44}


def test_gate_membership_is_per_image_and_defaults_to_running_yolo() -> None:
    """逐張查 gate，查不到預設「有病灶」——新 test 圖不會被靜默丟成佔位列。"""
    src = func_source("src/detect/yolo_infer.py", "infer")
    assert src.count("gate.get(iid, 1) == 0") == 2, "一次算總數、一次決定該張要不要跑 YOLO"
    assert "if gate_filter else {}" in src, "--no-gate 必須完全不載入 gate，走軟閘門路徑"


def test_augment_branch_downgrades_the_head_in_code() -> None:
    """TTA 需要 NMS 頭：`--augment` 與 `end2end=True` 同時出現時必須自動切頭。

    這條只讀來源（CI 上跑），執行面的驗證在有卡＋有權重的機器上做，
    指令見 docs/reproduction.md §TTA。文件號 0.205 就誕生在那條路上。
    """
    src = func_source("src/detect/yolo_infer.py", "infer")
    assert "if augment and end2end:" in src
    assert "end2end = False" in src
    assert "--augment" in func_source("src/detect/yolo_infer.py", "main") or \
        "--augment" in read_text("src/detect/yolo_infer.py")


def test_inference_runs_image_by_image_to_bound_vram() -> None:
    """32 GB 上 yolo26l＋高解析 CXR 批次推論會 OOM，所以逐張跑並在每 200 張清 cache。"""
    src = func_source("src/detect/yolo_infer.py", "infer")
    assert "torch.cuda.empty_cache()" in src
    assert "half=True" in src
    assert "for n, iid in enumerate(test_ids, 1):" in src
