"""文件與程式碼／證據的一致性：文件號必須能在倉裡找到對應的實體。

這一檔不測邏輯，測的是「對外宣告」。五種漂移都在這裡擋：

1. **路徑漂移**——文件用反引號寫死 `src/...`、`tools/...`，檔案改名或搬動後連結
   會變幽靈。倉裡沒有連結檢查器可用（`.mmd` 與表格內的路徑不是 Markdown 連結），
   所以直接掃反引號 token。
2. **數字漂移**——中英 README 的頭號成績（私榜 0.274／公榜 0.253）與證據檔雜湊
   前綴必須同時出現在兩邊；一份改到、另一份忘記，是雙語倉最常見的錯誤。
3. **參數漂移**——FINAL 鏈那七條推論的 `--conf 0.005` 與提交端 `--iou 0.25`。
   `wbf_ensemble` 的 CLI 預設是 0.55（GT 端用），文件若漏寫 0.25，照著跑會得到
   不同的集成，而分數差在 0.02 等級。
4. **權重表漂移**——`models/README.md` 那張表（檔名／bytes／SHA256）必須與
   `data/MANIFEST.json` 逐欄相同；兩邊是同一份事實的兩種寫法。
5. **快照漂移**——README 與 `docs/PROJECT_STRUCTURE.md` 都寫了「N passed／M skipped」。
   這種數字加一條測試就過期（本輪從 37 變成 88，文件當場落後），所以讓它跟
   `--collect-only` 的收集數對帳，而不是靠人記得改。
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from _contract import REPO_ROOT, load_json, read_text

DOC_FILES = ["README.md", "README.en.md", "models/README.md"] + [
    p.relative_to(REPO_ROOT).as_posix()
    for p in sorted((REPO_ROOT / "docs").glob("*.md"))
]

# 反引號裡這些開頭的路徑「本來就不在倉裡」：資料衍生品由腳本重建、權重放 HF。
ABSENT_BY_DESIGN = ("data/processed/", "data/features/", "runs/", "vinbigdata-chest-xray",
                    "sub_", "$B/", "$R/", "$S/")

# 刻意留在倉外、但文件必須說出名字的檔案（docs/PROJECT_STRUCTURE.md §5 那張表）。
DOCUMENTED_AS_NOT_SHIPPED = {"PACKAGING.md", "CLAUDE.md", "paper.md", "docs/paper.md"}


def _backticked_tokens(text: str) -> list[str]:
    return re.findall(r"`([^`\n]+)`", text)


def _path_claims(tok: str) -> bool:
    """這個 token 是不是「一個倉庫路徑」的宣稱？

    只承認含 `/` 的寫法。不含斜線的 token（`src.detect.yolo_infer` 這種模組名、
    `stage1_report.json` 這種產物檔名）不是路徑宣稱：前者由 import 測試負責，
    後者是執行後才存在的東西，寫進存在性檢查會產生一堆假陽性。
    """
    if " " in tok or "{" in tok or "*" in tok or "$" in tok:
        return False
    if not tok.endswith((".py", ".md", ".json", ".csv", ".yml", ".yaml", ".toml", ".txt",
                         ".parquet", ".mmd", ".pt", ".sh", ".cfg", ".ini")):
        return False
    return "/" in tok or tok == "LICENSE"


def _candidates(doc_rel: str, tok: str) -> list[Path]:
    """同一個 token 允許兩種寫法：相對倉庫根，或相對該文件自己所在的目錄。

    兩種都試是因為 docs 的表格慣於省掉前綴——`PROJECT_STRUCTURE.md` §4 那張表
    列的是 docs/ 底下的檔案，所以寫 `evidence/sub_*.csv` 也合理、寫
    `docs/evidence/sub_*.csv` 也合理。真正的死連結（兩種都找不到）才要擋。
    """
    here = (REPO_ROOT / doc_rel).parent
    return [Path(os.path.normpath(REPO_ROOT / tok)), Path(os.path.normpath(here / tok))]


def test_every_backticked_repo_path_exists() -> None:
    missing: list[str] = []
    for rel in DOC_FILES:
        for tok in _backticked_tokens(read_text(rel)):
            if not _path_claims(tok) or tok.startswith(ABSENT_BY_DESIGN) \
                    or tok in DOCUMENTED_AS_NOT_SHIPPED:
                continue
            if not any(c.exists() for c in _candidates(rel, tok)):
                missing.append(f"{rel}: {tok}")
    assert not missing, "文件引用了不存在的倉庫路徑：\n" + "\n".join(missing)


def test_headline_numbers_match_between_the_two_readmes() -> None:
    zh, en = read_text("README.md"), read_text("README.en.md")
    for token in ("0.274", "0.253", "157c0c99"):
        assert token in zh, f"README.md 少了 {token}"
        assert token in en, f"README.en.md 少了 {token}"
    # 0.222 是起點、0.274 是終點；把「突破幅度」寫錯比寫錯終點更糟
    assert "0.222" in zh and "0.222" in en


def test_final_chain_flags_are_written_in_full_both_places() -> None:
    repro, models = read_text("docs/reproduction.md"), read_text("models/README.md")
    assert repro.count("--conf 0.005") >= 8, "FINAL 鏈應有七條推論＋一段說明提到 --conf 0.005"
    assert "--iou 0.25" in repro
    assert "--iou 0.25" in models
    assert "0.55" in models, "必須同時說明 0.55 是 GT 端，否則讀者會以為兩個 0.25/0.55 有關"
    for flag in ("--weights", "--out", "--augment"):
        assert flag in repro


def test_final_chain_lists_seven_inference_runs() -> None:
    repro = read_text("docs/reproduction.md")
    lines = [ln for ln in repro.splitlines() if "src.detect.yolo_infer" in ln and "--conf 0.005" in ln]
    assert len(lines) == 7, f"FINAL 是 7-way WBF，文件列了 {len(lines)} 條：{lines}"
    tta = [ln for ln in lines if "--augment" in ln]
    assert len(tta) == 3, "TTA 三條（base／baselast／rare），specialist 不做 TTA"
    assert "src.detect.wbf_ensemble" in repro


def test_weights_table_matches_the_manifest() -> None:
    weights = load_json("data/MANIFEST.json")["project_weights_not_shipped_here"]
    models = read_text("models/README.md")
    assert len(weights) == 4
    total = 0
    for w in weights:
        assert w["expected_path"] in models, f"models/README.md 沒列 {w['expected_path']}"
        assert w["sha256"] in models, f"SHA256 對不上：{w['name']}"
        assert f"{w['bytes']:,}" in models, f"bytes 對不上：{w['name']}"
        total += w["bytes"]
    assert f"{total:,}" in models, "README 的合計體積要等於四支檔案之和"


def test_no_finding_rate_is_stated_consistently() -> None:
    """1,999／3,000＝66.6% 無病灶是整條鏈的前提；數字若各處不同，其中一處必錯。"""
    ev = load_json("data/MANIFEST.json")["evidence_shipped"][0]
    assert ev["measured_no_finding_rows"] + ev["measured_rows_with_boxes"] == ev["measured_rows"] == 3000
    for rel in ("README.md", "docs/results.md"):
        text = read_text(rel)
        assert "1,999" in text or "1999" in text, f"{rel} 未寫出無病灶張數"


def test_citation_and_repo_urls_are_the_same_everywhere() -> None:
    urls = set()
    for rel in DOC_FILES:
        urls.update(re.findall(r"https://github\.com/[\w./-]+", read_text(rel)))
        urls.update(re.findall(r"https://huggingface\.co/[\w./-]+", read_text(rel)))
    # GitHub 帳號是 NextBai，Hugging Face 帳號是 LawrenceBai（同一人的兩套身分）；
    # 權重倉與結果板 Space 都用後者。白名單刻意不放行 huggingface.co/NextBai/，
    # 那樣一旦哪天又寫錯命名空間，這條測試會直接擋下來。
    bad = [u for u in urls if not u.startswith(("https://github.com/NextBai/",
                                               "https://huggingface.co/LawrenceBai/", "https://huggingface.co/spaces/LawrenceBai/",
                                               "https://huggingface.co/microsoft/", "https://github.com/ultralytics/",
                                               "https://github.com/facebookresearch/", "https://github.com/facebook/"))]
    assert not bad, f"文件出現非預期的自有 repo URL：{bad}"


def test_docs_never_promise_a_file_that_was_left_out() -> None:
    """以「見 xxx.md」形式指向的同目錄文件必須真的在 docs/ 裡。

    `PACKAGING.md`／`CLAUDE.md`／`paper.md` 是刻意不隨成果發布的（理由寫在
    docs/PROJECT_STRUCTURE.md §5），所以它們是白名單，不是漏網。
    """
    listed = {p.name for p in (REPO_ROOT / "docs").iterdir()} | {p.name for p in REPO_ROOT.glob("*.md")}
    broken: list[str] = []
    for rel in DOC_FILES:
        for tok in _backticked_tokens(read_text(rel)):
            if tok.endswith(".md") and "/" not in tok and tok not in listed \
                    and tok not in DOCUMENTED_AS_NOT_SHIPPED:
                broken.append(f"{rel} → {tok}")
    assert not broken, f"指向不存在的 docs 檔：{broken}"


#: 文件寫死的 pytest 快照字樣（`N passed／M skipped` 這一類）。
_DIST = re.compile(r"(\d+)\s+passed[,／]\s*(\d+)\s+skipped")


def _collection_census() -> tuple[int, int]:
    """回傳 (收集到的測試 id 數, 整檔被模組層 importorskip 掉的文件數)。

    後者要單獨算是因為 `test_yolo_train_frozenbn.py` 那種檔案：它的 `def test` 一條都
    不會進 collect 清單（import 階段就 Skipped），但在執行報告裡貢獻**一個** skipped
    條目。漏掉這一個，文件數字與收集數就永遠差一條。
    """
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--collect-only",
                        "-o", "addopts=", "-p", "no:cacheprovider"], cwd=REPO_ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = r.stdout + r.stderr
    ids = [ln.strip() for ln in out.splitlines() if "::" in ln and ln.strip().startswith("tests")]
    assert ids, f"collect-only 沒拿到測試 id：\n{out[-500:]}"
    per_file: dict[str, int] = {}
    for i in ids:
        f = i.split("::", 1)[0].replace("\\", "/")
        per_file[f] = per_file.get(f, 0) + 1
    whole_file_skips = 0
    for py in sorted((REPO_ROOT / "tests").glob("test_*.py")):
        rel = f"tests/{py.name}"
        has_tests = bool(re.search(r"^def test", py.read_text(encoding="utf-8"), re.M))
        if has_tests and per_file.get(rel, 0) == 0:
            whole_file_skips += 1
    return len(ids), whole_file_skips


def test_documented_test_distribution_is_not_stale() -> None:
    """把文件寫的 pass／skip 快照跟實際收集數對帳。

    不釘死 89 這個數——只驗恆等式 `passed + skipped == 收集 id 數 + 整檔跳過數`。
    加了測試而文件沒跟著改，等式立刻不成立。為甚麼不直接跑一次 pytest 讀總結行？
    因為 skip 數取決於這台機器有沒有本地 PNG／特徵快取，那樣會把「資料齊全的開發機」
    判成失敗；收集數則與資料無關，兩邊都穩定。四份文件的快照彼此也必須是同一組數字。
    """
    claims = {}
    for rel in ("README.md", "README.en.md", "docs/PROJECT_STRUCTURE.md", "docs/reproduction.md"):
        hits = _DIST.findall(read_text(rel))
        assert hits, f"{rel} 沒寫明 pytest 分佈"
        claims[rel] = {(int(a), int(b)) for a, b in hits}
    pairs = {p for s in claims.values() for p in s}
    assert len(pairs) == 1, f"四份文件的 pytest 分佈不一致：{claims}"
    passed, skipped = pairs.pop()
    ids, whole_file_skips = _collection_census()
    assert passed + skipped == ids + whole_file_skips, (
        f"文件寫 {passed} passed／{skipped} skipped（共 {passed + skipped} 條），"
        f"實際收集 {ids} 條 id 加 {whole_file_skips} 個整檔跳過 = {ids + whole_file_skips} 條 "
        "→ 文件過期或新增測試未同步，請把四份一起更新")
