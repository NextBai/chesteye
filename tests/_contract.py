"""測試用的唯讀工具：以 AST 取模組常數、算雜湊、讀證據提交檔。

這裡的函式刻意不 import 被測腳本（`yolo_export`、`yolo_infer` 在模組層需要
pandas／ultralytics 的機率很高，且 `yolo_train` 一定要 torch）。AST 解析只讀
文字，因此在純 Python 3.12 環境也能跑——這是 CI 只裝 `requirements-test.txt`
卻仍能釘住常數契約的原因。真正需要 import 的測試（prediction_string、
config）自己 import，那些模組是純標準庫＋numpy。
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: 表達式太複雜（Path 拼接、`len(config.CLASS_NAMES) - 1`）時放進字典的記號。
UNPARSED = "<<unparsed>>"

_CONST = re.compile(r"^[A-Z][A-Z0-9_]*$")

EVIDENCE_CSV = REPO_ROOT / "docs" / "evidence" / "sub_wbf7_raretta_iou025.csv"


def read_text(rel: str) -> str:
    return (REPO_ROOT / rel).read_bytes().decode("utf-8")


def load_json(rel: str) -> dict:
    return json.loads(read_text(rel))


def sha256(rel: Path | str) -> str:
    p = Path(rel)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return hashlib.sha256(p.read_bytes()).hexdigest()


def module_constants(rel: str, root: Path | None = None) -> dict:
    """回傳 {模組層大寫常數: 值}；折不動的值給 UNPARSED。"""
    root = root or REPO_ROOT
    src = (root / rel).read_bytes().decode("utf-8")
    out: dict = {}
    for node in ast.parse(src).body:
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        for t in targets:
            if isinstance(t, ast.Name) and _CONST.match(t.id):
                try:
                    out[t.id] = ast.literal_eval(node.value)  # type: ignore[arg-type]
                except Exception:
                    out[t.id] = UNPARSED
    return out


def func_source(rel: str, name: str) -> str:
    """取某個頂層函式的原始碼片段（含裝飾器以下的本體），供來源層斷言。"""
    src = (REPO_ROOT / rel).read_bytes().decode("utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(src, node) or ""
    raise KeyError(f"{rel} 沒有頂層函式 {name}")


def cli_defaults(rel: str, func: str = "main") -> dict[str, object]:
    """抽出 `ap.add_argument("--x", ..., default=D)` 的預設值。

    文件裡的參數表（docs/INFER.md）與 argparse 的一致性只能這樣比對：
    直接 import 會觸發 ultralytics，且 `main()` 一跑就結束行程。
    """
    body = func_source(rel, func)
    tree = ast.parse(body)
    out: dict[str, object] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        flag = str(node.args[0].value)
        kw = {k.arg: k.value for k in node.keywords}
        if "default" in kw:
            try:
                out[flag] = ast.literal_eval(kw["default"])
            except Exception:
                out[flag] = UNPARSED
        else:
            action = kw.get("action")
            out[flag] = "flag" if isinstance(action, ast.Constant) and action.value == "store_true" else None
    return out


def code_string_literals(rel: str) -> list[str]:
    """取模組裡「出現在程式碼中」的字串常數，排除 docstring。

    為什麼要排除 docstring：說明文字裡重述 `"14 1 0 0 1 1"` 是**好事**（讀者需要
    看到實際字串），但程式碼裡重述它是漂移的開端——同一份 6 欄契約曾經散在 6 個
    地方，`prediction_string.py` 抽出來的就是為了讓它只有一處。這條斷言只擋後者。
    """
    src = (REPO_ROOT / rel).read_bytes().decode("utf-8")
    tree = ast.parse(src)
    docstrings: set[int] = set()

    def _mark(node) -> None:
        body = getattr(node, "body", None)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            docstrings.add(id(body[0].value))

    _mark(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _mark(node)
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docstrings]


def evidence_rows() -> list[tuple[str, str]]:
    """證據提交檔 → [(image_id, PredictionString)]（標準庫解析，不依賴 pandas）。

    該檔是 CRLF（byte-identical 要求，見 .gitattributes），且 PredictionString
    內含空格但不含逗號，因此以 split(\",\", 1) 切欄是安全的。
    """
    text = EVIDENCE_CSV.read_bytes().decode("utf-8")
    lines = [ln for ln in text.replace("\r\n", "\n").split("\n") if ln]
    assert lines[0] == "image_id,PredictionString", f"證據檔表頭異常：{lines[0]!r}"
    out: list[tuple[str, str]] = []
    for ln in lines[1:]:
        iid, _, ps = ln.partition(",")
        out.append((iid, ps))
    return out
