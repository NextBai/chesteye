"""三支發布閘門本身也要有測試。

`tools/` 那三支腳色是「守門人」，但它們自己也會壞：對照表漏字、例外清單被改掉、
`iter_targets` 的副檔名清單少了類別，結果都是「閘門綠燈、倉裡照樣有髒東西」。
這一檔不重複跑 stdout，而是直接 import 腳本、斷言它們的回傳值與設定，
這樣 CI 失敗時列出來的是具體條目，不是三支腳本的 print 格式。
"""
from __future__ import annotations

import path_depth_audit as depth
import repo_hygiene as hygiene
import zh_variant_scan as zhv

from _contract import EVIDENCE_CSV, REPO_ROOT, func_source, read_text


def test_hygiene_registers_all_seven_checks() -> None:
    body = func_source("tools/repo_hygiene.py", "run_all")
    for fn in ("check_absolute_paths", "check_dead_links", "check_oversize",
               "check_line_endings", "check_secrets", "check_excluded_content",
               "check_agent_files"):
        assert hasattr(hygiene, fn), f"少了檢查 {fn}"
        assert fn in body, f"run_all() 沒把 {fn} 排進去，CI 不會擋"


def test_hygiene_passes_on_the_shipped_tree() -> None:
    violations = hygiene.run_all(REPO_ROOT)
    assert not violations, "倉庫整潔閘門有違規：\n" + "\n".join(violations)


def test_hygiene_exceptions_are_still_the_documented_ones() -> None:
    """兩個例外清單都是「刻意留的口子」，被人順手填東西就違反了原本的約定。"""
    assert hygiene.LINE_ENDING_EXEMPT == {EVIDENCE_CSV.relative_to(REPO_ROOT).as_posix()}
    assert hygiene.ALLOWED_ABS_HITS == set(), \
        "ALLOWED_ABS_HITS 目前應為空；要放絕對路徑前先更新 docs/PROJECT_STRUCTURE.md §3"
    assert EVIDENCE_CSV.exists()
    assert "-text" in read_text(".gitattributes"), "證據檔必須在 .gitattributes 裡關掉行尾轉換"


def test_simplified_glyph_table_covers_this_repo_slips() -> None:
    """本專案實際流出過的滑字，一律以碼位寫進斷言，避免註解裡的字被編輯器改回來。"""
    table = zhv.SIMPLIFIED_TO_TRADITIONAL
    assert len(table) >= 200, f"對照表只剩 {len(table)} 條，明顯被剪過"
    slips = [(0x4E0E, 0x8207), (0x5F53, 0x7576), (0x7EA6, 0x7D04),
             (0x4F53, 0x9AD4), (0x865A, 0x865B), (0x4E1C, 0x6771), (0x52A1, 0x52D9),
             (0x4EEC, 0x5011), (0x51E0, 0x5E7E), (0x9608, 0x95BE), (0x4E8E, 0x65BC),
             (0x575A, 0x5805), (0x573A, 0x5834), (0x5706, 0x5713), (0x4E13, 0x5C08),
             (0x8F6C, 0x8F49), (0x8BAD, 0x8A13), (0x7EC3, 0x7DF4), (0x8BEF, 0x8AA4),
             (0x6CA1, 0x6C92), (0x62A0, 0x6473), (0x998F, 0x993E), (0x53D1, 0x767C),
             # 第四批：拿本倉字典去掃兄弟發布樹時發現的缺口
             (0x51CF, 0x6E1B), (0x5219, 0x5247), (0x626B, 0x6383), (0x4FA5, 0x50E5),
             (0x9971, 0x98FD), (0x8BE5, 0x8A72), (0x4ED3, 0x5009)]
    for simp, trad in slips:
        assert chr(simp) in table, f"對照表少了 {chr(simp)}（U+{simp:04X}）"
        assert ord(table[chr(simp)]) == trad, \
            f"{chr(simp)} 的正字應是 {chr(trad)}（U+{trad:04X}），實得 {table[chr(simp)]}"


def test_two_use_glyphs_are_not_in_the_table() -> None:
    """繁簡兩用的字不收進對照表，收了就會誤判——這是腳本 docstring 裡那條邊界。"""
    for ch in "干台布内才了核床吃群系面注分占划准":
        assert ch not in zhv.SIMPLIFIED_TO_TRADITIONAL, f"{ch} 是兩用字，不該列為簡體專用"


def test_glyph_scan_finds_nothing_and_covers_extensionless_files() -> None:
    targets = zhv.iter_targets([zhv.REPO_ROOT])
    names = {p.name for p in targets}
    for must in {".gitignore", ".gitattributes", "LICENSE"}:
        assert must in names, f"掃描清單漏了 {must}（靠副檔名篩會整批漏掉）"
    hits = []
    for p in targets:
        hits.extend((p.name, ln, bad) for ln, bad, _ in zhv.scan_file(p))
    assert not hits, f"仍有簡體字形：{hits}"
    assert zhv.SELF not in targets, "對照表自己必然含簡體碼位，必須跳過"


def test_path_depth_audit_is_clean() -> None:
    """`audit()` 回傳全部 ROOT 表達式（第 4 欄是寫的值、第 5 欄是該深的值），相符才算過。"""
    rows = depth.audit(REPO_ROOT)
    bad = [r for r in rows if r[3] != r[4]]
    assert rows, "一支 ROOT 表達式都沒掃到，代表規則壞了而不是通過"
    assert not bad, "`__file__` 推倉庫根的深度與實際深度不符：" + repr(bad)


def test_docs_describe_the_gates_that_exist() -> None:
    """docs/PROJECT_STRUCTURE.md §3 那張表是外界認識這三道閘的唯一入口。"""
    section = read_text("docs/PROJECT_STRUCTURE.md")
    for tool in ("repo_hygiene.py", "zh_variant_scan.py", "path_depth_audit.py"):
        assert tool in section, f"§3 沒提到 {tool}"
    assert "requirements-test.txt" in section
