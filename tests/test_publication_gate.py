"""發布閘門：這個目錄「作為對外成果」的每一條硬性條件。

與 `tools/repo_hygiene.py` 的分工：hygiene 掃的是**文字内容**（絕對路徑、憑證形狀、
死連結、行尾、應排除字樣），這一檔掃的是**檔案系統事實**——什麼檔案在不在這裡、
位元組對不對、依賴清單是不是 CPU 版。發布前最致命的兩種失誤都屬於後半段：
把 DICOM／權重誤放進倉（授權與體積問題），以及證據檔被重新整理過（SHA256 不再
等於當初上傳 Kaggle 的那一份，「可自行覆核」這句話當場失效）。
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from _contract import EVIDENCE_CSV, REPO_ROOT, load_json, read_text

SKIP_DIR_PARTS = {".git", ".pytest_cache", "__pycache__", ".venv", "venv", ".mypy_cache"}

#: 與 `src/detect/prediction_string.py` 同一個字串；這裡重打是為了把「證據檔本身」
#: 當外部事實來驗，而不是拿被測程式碼的輸出去驗證它自己。
PLACEHOLDER = "14 1 0 0 1 1"

#: 授權或體積因素禁止進倉的副檔名（DICOM 衍生品＋權重＋壓縮檔）
FORBIDDEN_SUFFIXES = {".dcm", ".dicom", ".png", ".jpg", ".jpeg", ".npy", ".npz",
                      ".parquet", ".pt", ".pth", ".safetensors", ".zip", ".tar", ".gz",
                      ".pdf", ".7z", ".mp4"}


def shipped_files() -> list[Path]:
    out = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        parts = p.relative_to(REPO_ROOT).parts
        if SKIP_DIR_PARTS & set(parts):
            continue
        out.append(p)
    return out


def test_no_dataset_or_weight_files_in_the_tree() -> None:
    hits = [str(p.relative_to(REPO_ROOT).as_posix()) for p in shipped_files()
            if p.suffix.lower() in FORBIDDEN_SUFFIXES]
    assert not hits, "發現禁止隨成果發布的檔案：\n" + "\n".join(hits)


def test_no_oversize_file_beyond_the_evidence_csv() -> None:
    """證據檔 1,480,716 bytes 是倉裡最大的檔；超過 2 MB 幾乎必然是誤放的資料或權重。"""
    heavy = [(p.relative_to(REPO_ROOT).as_posix(), p.stat().st_size)
             for p in shipped_files() if p.stat().st_size > 2_000_000]
    assert not heavy, f"體積異常的檔案（可能是資料／權重誤入）：{heavy}"


def test_data_and_models_dirs_ship_only_their_documents() -> None:
    assert sorted(p.name for p in (REPO_ROOT / "data").iterdir()) == ["MANIFEST.json", "README.md"]
    assert sorted(p.name for p in (REPO_ROOT / "models").iterdir()) == ["README.md"]


def test_evidence_csv_is_byte_identical_to_the_manifest() -> None:
    ev = load_json("data/MANIFEST.json")["evidence_shipped"][0]
    raw = EVIDENCE_CSV.read_bytes()
    assert len(raw) == ev["bytes"], "證據檔大小變了 → 它已不是當初上傳 Kaggle 的那一份"
    assert hashlib.sha256(raw).hexdigest() == ev["sha256"], "證據檔 SHA256 對不上 MANIFEST"
    assert b"\r\n" in raw, "證據檔必須維持 CRLF（.gitattributes 對它設了 -text）"


def test_evidence_csv_measured_stats_match_the_manifest() -> None:
    ev = load_json("data/MANIFEST.json")["evidence_shipped"][0]
    rows = [ln for ln in EVIDENCE_CSV.read_bytes().decode("utf-8").replace("\r\n", "\n").split("\n")[1:] if ln]
    toks = [r.partition(",")[2].split() for r in rows]
    finding = [t for t in toks if t != PLACEHOLDER.split()]
    assert len(rows) == ev["measured_rows"] == 3000
    assert len(rows) - len(finding) == ev["measured_no_finding_rows"]
    assert len(finding) == ev["measured_rows_with_boxes"]
    # `measured_total_boxes` 數的是**病灶框**，不含 1,999 列佔位（每列佔位自己也佔 6 個 token）
    assert sum(len(t) // 6 for t in finding) == ev["measured_total_boxes"]
    classes = {int(t[0]) for t in finding}
    assert len(classes) == ev["measured_classes_present"]
    assert classes == set(range(14)), "類別必須是 0–13；14 只能以佔位列出現"


def test_no_no_finding_placeholder_row_is_mixed_with_boxes() -> None:
    """同一列不能同時有病灶框與佔位 class 14——Kaggle 會把 14 當成第 15 類去比對。"""
    lines = [ln for ln in EVIDENCE_CSV.read_bytes().decode("utf-8").replace("\r\n", "\n").split("\n")[1:] if ln]
    for ln in lines:
        toks = ln.partition(",")[2].split()
        cls = [int(t) for t in toks[::6]]
        if 14 in cls:
            assert cls == [14] and len(toks) == 6, f"佔位列混入病灶框：{ln[:80]}"


def _requirement_names(rel: str) -> list[str]:
    """只取依賴行，跳過註解——註解裡寫「不要放 torch」不是違規。"""
    out = []
    for ln in read_text(rel).splitlines():
        ln = ln.split("#", 1)[0].strip()
        if ln and not ln.startswith("-"):
            out.append(ln.lower())
    return out


def test_requirements_split_is_cpu_versus_gpu() -> None:
    """`requirements-test.txt` 必須能裝在沒有 CUDA 的機器上——這是 CI 全部契約測試的前提。"""
    test_req = _requirement_names("requirements-test.txt")
    for banned in ("torch", "ultralytics", "cuda", "timm", "transformers", "albumentations"):
        assert not any(req.startswith(banned) for req in test_req), \
            f"requirements-test.txt 含 GPU／重堆依賴：{banned}"
    for needed in ("pytest", "numpy", "pandas", "pyarrow", "scikit-learn",
                   "ensemble-boxes", "opencv", "pydicom", "pyyaml"):
        assert any(req.startswith(needed) for req in test_req), f"requirements-test.txt 少了 {needed}"
    gpu_req = _requirement_names("requirements.txt")
    assert any(r.startswith("torch") for r in gpu_req)
    assert any(r.startswith("ultralytics") for r in gpu_req)
    assert all("==" in r for r in gpu_req), "訓練環境要釘死版本，否則重現不了 0.274"


def test_no_personal_identifiers() -> None:
    """對外成果只以「名次」稱他人，也不該留下電子郵件形狀的字串。

    絕對路徑由 `tools/repo_hygiene.py` 的 `check_absolute_paths` 負責——它的規則比
    這裡能寫的更完整（Windows 碟、家目錄、Desktop 都管），且由 `test_repo_gates.py`
    驗證它真的會跑。這裡只補它不管的那一種。
    """
    email = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    offenders: list[str] = []
    for p in shipped_files():
        if p.suffix.lower() not in {".md", ".py", ".json", ".yml", ".yaml", ".txt", ".toml", ".mmd", ".csv"}:
            continue
        if email.search(p.read_text(encoding="utf-8", errors="ignore")):
            offenders.append(p.relative_to(REPO_ROOT).as_posix())
    assert not offenders, f"可能含電子郵件的檔案：{offenders}"


def test_license_is_the_full_agpl_text() -> None:
    text = read_text("LICENSE")
    assert text.startswith("GNU AFFERO GENERAL PUBLIC LICENSE")
    assert "Version 3" in text
    assert len(text) > 30_000, "LICENSE 看起來不是全文"


def test_no_internal_working_files_leaked_into_the_release() -> None:
    """AI 協作檔、論文與打包紀錄屬工作過程而非成果（docs/PROJECT_STRUCTURE.md §5）。"""
    banned_names = {"CLAUDE.md", "AGENTS.md", "QODER.md", "PACKAGING.md", "paper.md"}
    hits = [p.relative_to(REPO_ROOT).as_posix() for p in shipped_files()
            if p.name in banned_names or p.name == ".DS_Store"]
    assert not hits, f"不該發布的工作檔在樹裡：{hits}"
    assert not (REPO_ROOT / ".claude").exists()


def test_ci_workflow_matches_this_repo_not_the_previous_one() -> None:
    """CI 是複製別的倉改來的，最容易留下別專案的步驟名與依賴清單。"""
    ci = read_text(".github/workflows/ci.yml")
    assert "requirements-test.txt" in ci, "CI 未安裝 CPU 依賴清單"
    assert "python -m pytest" in ci
    for gate in ("repo_hygiene.py", "zh_variant_scan.py", "path_depth_audit.py"):
        assert gate in ci, f"CI 少了閘門 {gate}"
    assert '"3.12"' in ci, "CI 的 Python 版本要與訓練環境（3.12）一致"
    leftovers = [w for w in ("seatrash", "taxonomy", "marine", "debris", "pytest==9.2.0") if w in ci.lower()]
    assert not leftovers, f"CI 檔殘留上一個專案的字樣：{leftovers}"
