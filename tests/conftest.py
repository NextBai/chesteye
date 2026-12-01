"""pytest 共用設定：路徑、GPU 跳過規則。

**路徑**：`tools/` 裡那三支閘門（repo_hygiene／zh_variant_scan／path_depth_audit）
被 `test_repo_gates.py` 直接 import，讓違規時 pytest 能列出具體條目，而不必再去
翻工具的 stdout。`_contract.py` 住在 tests/ 自身，也需要這條路徑。

**依賴**：CPU 環境裝 `requirements-test.txt` 就夠——numpy、pandas、pyarrow、
scikit-learn（`yolo_infer` 在模組層 import `stage1_classifier`，後者用 sklearn）。
torch 不在清單裡，且必須不在：`test_inference_contract.py` 有一條斷言專門檢查
`src.detect` 是否偷偷在模組層拉進 torch。

**GPU 標記**：pyproject 註冊了 `gpu` marker，宣示「有 GPU 才跑」。這裡把它實作出
來——沒有 torch 或沒有 CUDA 裝置時直接 skip，而不是讓它變成一個只是註解的標記。
目前倉裡沒有真正需要 GPU 的測試（需要權重的驗證都在 docs/reproduction.md 的指令
裡，由人在有卡的機器上執行），這條規則的用途是：未來加 GPU 測試時不會拖垮 CI。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent

for p in (REPO_ROOT, TESTS_DIR, REPO_ROOT / "tools"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)


def pytest_runtest_setup(item: pytest.Item) -> None:
    if not item.get_closest_marker("gpu"):
        return
    pytest.importorskip("torch", reason="gpu-marked test needs the torch stack")
    import torch  # noqa: PLC0415 - only reached when torch is installed

    if not torch.cuda.is_available():
        pytest.skip("gpu-marked test needs a CUDA device")
