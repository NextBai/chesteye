"""對外 URL 白名單：倉裡每個 Markdown 的 GitHub／Hugging Face 連結，只能落在自己的
repo／model／Space、四條兄弟倉索引，或明確列出的上游資產。

擋的是三種發布時最難用眼睛抓出來的錯誤：

1. **namespace 漂移**——本倉的 GitHub 帳號是 `NextBai`，但 Hugging Face 的權重倉與
   結果板 Space 都掛在 `LawrenceBai`；寫錯一邊，CI 不會紅，只有讀者點下去才會看到 404。
2. **幽靈資源**——還沒建立的 model repo 或 Space 不會在 push 時報錯；白名單逼每個新
   名稱都經過人的判斷。
3. **上游不可追溯**——外部模型與權重來源必須逐條列在這裡，而不是隨手貼連結。

這一檔刻意不連網：CI 不依賴外部可用性，也不讓網路波動變成紅燈。它保證的是「倉裡
宣稱的網址，正好是我們打算讓讀者看到的那幾條」。要新增合法連結，就把它的確切
prefix 加進 ALLOW_PREFIXES，並在 commit 訊息說明那是什麼。

本檔與 `test_docs_match_code.py::test_citation_and_repo_urls_are_the_same_everywhere`
互補：後者管「引用格式在幾份文件之間是否一致」，本檔管「每一條網址是否為我們打算
公開的資產」。兩者的掃描範圍都是全倉 `*.md`。
"""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

URL_RX = re.compile(r"https://(?:github\.com|huggingface\.co)/[\w./-]+")

SKIP_DIR_PARTS = {".git", "node_modules", "__pycache__", ".pytest_cache"}

# 自有資產（repo／model／Space）＋ README 的兄弟倉索引，逐條列明。
ALLOW_PREFIXES = (
    "https://github.com/NextBai/vinbigdata-cxr-detection",  # 本倉，含 /issues 與 CI badge
    "https://github.com/NextBai/chest-xray-radlora",  # 兄弟倉：CXR 分類／報告
    "https://github.com/NextBai/cxr-grounded-report",  # 兄弟倉：CXRxVLM 報告線
    "https://github.com/NextBai/pcb-defect-detection",  # 兄弟倉：PCB 瑕疵偵測
    "https://github.com/NextBai/seatrash-marine-debris",  # 兄弟倉：海廢影像辨識
    "https://huggingface.co/LawrenceBai/vinbigdata-cxr-yolo26l",  # 權重倉
    "https://huggingface.co/spaces/LawrenceBai/vinbigdata-results",  # 靜態結果板
)

_BOUNDARY = "/#:?"


def _doc_paths() -> list[Path]:
    out: list[Path] = []
    for p in sorted(REPO_ROOT.rglob("*.md")):
        if SKIP_DIR_PARTS.intersection(p.parts):
            continue
        out.append(p)
    return out


def _allowed(url: str) -> bool:
    for prefix in ALLOW_PREFIXES:
        if url == prefix or url.startswith(prefix + ".git"):
            return True
        if url.startswith(prefix) and url[len(prefix)] in _BOUNDARY:
            return True
    return False


def test_repo_urls_stay_inside_the_allowlist() -> None:
    offenders: list[str] = []
    seen: set[str] = set()
    for path in _doc_paths():
        text = path.read_bytes().decode("utf-8", errors="replace")
        for url in URL_RX.findall(text):
            seen.add(url)
            if not _allowed(url):
                rel = path.relative_to(REPO_ROOT).as_posix()
                offenders.append(rel + ": " + url)
    detail = "\n".join(sorted(set(offenders)))
    assert not offenders, "文件出現白名單外的 GitHub／Hugging Face 連結：\n" + detail
    assert seen, "倉裡沒有任何 GitHub／Hugging Face 連結，白名單可能已過期"
