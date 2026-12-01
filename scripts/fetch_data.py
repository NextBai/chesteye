#!/usr/bin/env python3
"""fetch_data.py — VinBigData CXR 偵測專案的資產取得指引與驗證。

設計原則
--------
1. **絕不自動下載競賽資料**。Kaggle 競賽規則明文禁止把 Competition Data
   提供給未參賽的第三方（原文見 `data/MANIFEST.json` 的 redistribution 欄位），
   所以本腳本只印指令、只做驗證，不代跑下載。
2. **不編造連結**。`MANIFEST.json` 每筆來源都帶 `url_verified`／
   `license_verified`，true 代表 2026-12-01 實際開頁查過，false 代表只有留存
   記錄、尚未查核；腳本照實標示。
3. **可中斷重跑**。衍生檔（PNG／parquet／npy）全部由 `src/` 重建成，
   既有輸出會被跳過；本腳本不產生任何資料檔。

用法
----
    python scripts/fetch_data.py --list          # 列來源、授權、驗證狀態
    python scripts/fetch_data.py --guide         # 完整取得與重建順序
    python scripts/fetch_data.py --verify-only   # 比對本機權重／證據檔的 SHA256
    python scripts/fetch_data.py --mkdirs        # 建立預期目錄結構
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "data" / "MANIFEST.json"
CHUNK = 1 << 20


def load_manifest() -> dict:
    with MANIFEST_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def status_of(rel_path: str, expect_bytes: int | None, expect_sha: str | None) -> str:
    p = REPO_ROOT / rel_path
    if not p.exists():
        return "missing"
    if expect_bytes is not None and p.stat().st_size != expect_bytes:
        return "size-mismatch"
    if expect_sha is not None and sha256_of(p) != expect_sha:
        return "sha256-mismatch"
    return "ok"


def cmd_verify(man: dict) -> int:
    rows: list[tuple[str, str]] = []
    for item in man.get("project_weights_not_shipped_here", []):
        rows.append((item["expected_path"], status_of(item["expected_path"], item.get("bytes"), item.get("sha256"))))
    for item in man.get("evidence_shipped", []):
        rows.append((item["path"], status_of(item["path"], item.get("bytes"), item.get("sha256"))))
    width = max(len(r) for r, _ in rows)
    bad = 0
    for rel, st in rows:
        if st != "ok":
            bad += 1
        print(f"{'OK  ' if st == 'ok' else '----'} {rel.ljust(width)}  {st}")
    weights = [r for r, s in rows if r.startswith("runs/")]
    print(
        f"\n檢查 {len(rows)} 檔，不符 {bad} 檔。"
        f"\n其中 4 支訓練權重不在 git 內（{len(weights)} 條 expected_path 為 missing 屬正常），"
        "請依 models/README.md 自 Hugging Face 取得後放回原路徑，再跑一次本指令應全數 OK。"
    )
    return 0


def cmd_list(man: dict) -> int:
    print("== 資料集 ==")
    for d in man.get("datasets", []):
        osi = {"true": "OSI ✓", "false": "OSI ✗", "none": "OSI ?"}[str(d.get("license_osi_approved")).lower()]
        print(f"  {d['name']}")
        print(f"    授權    : {d.get('license')}（{osi}）  頁面查核: {d.get('url_verified')}  條款查核: {d.get('license_verified')}")
        print(f"    可再散佈: 見 MANIFEST redistribution 欄")
        print(f"    角色    : {d.get('role')}")
    print("\n== 外部模型 ==")
    for m in man.get("external_models", []):
        print(f"  {m['name']}")
        print(f"    授權    : {m.get('license')}  （license_verified={m.get('license_verified')}，gated={m.get('gated', False)}）")
        print(f"    取得    : {m.get('acquisition')}")
    print("\n== 本專案訓練產出權重（不放 GitHub，放 Hugging Face）==")
    for w in man.get("project_weights_not_shipped_here", []):
        print(f"  {w['name']}  {w['bytes'] / 1e6:.1f} MB  sha256={w['sha256'][:12]}…")
    print("\n== 可重建衍生檔（不進 git）==")
    for a in man.get("derived_artifacts_rebuildable", []):
        print(f"  {a['path']}\n    ← {a['how']}")
    return 0


def cmd_guide(man: dict) -> int:
    d = man["datasets"][0]
    print(GUIDE)
    print("\n== 逐源指引（取自 MANIFEST，不另編造連結）==")
    print(f"\n[{d['name']}]")
    print(f"  首頁    : {d['homepage']}  (url_verified={d['url_verified']})")
    print(f"  授權    : {d['license']}")
    print(f"  再散佈: {d['redistribution']}")
    print(f"  取得    : {d['acquisition']}")
    print(f"  引用    : {d['citation']}")
    for k, v in d["expected_paths"].items():
        print(f"  預期位置: {k} → {v}")
    print("\n== 外部模型 ==")
    for m in man.get("external_models", []):
        print(f"  {m['name']}: {m['acquisition']}")
    print("\n== 本專案權重 ==")
    print("  見 models/README.md（Hugging Face repo + SHA256SUMS）")
    return 0


def cmd_mkdirs() -> int:
    dirs = [
        "vinbigdata-chest-xray-abnormalities-detection/train",
        "vinbigdata-chest-xray-abnormalities-detection/test",
        "data/processed/png/train",
        "data/processed/png/test",
        "data/processed/meta",
        "data/features/train",
        "data/features/test",
        "data/yolo",
        "data/yolo_rare",
        "data/yolo_specialist",
        "runs/detect/vinbig",
    ]
    for rel in dirs:
        p = REPO_ROOT / rel
        p.mkdir(parents=True, exist_ok=True)
        keep = p / ".gitkeep"
        if not any(p.iterdir()):
            keep.touch()
    print(f"建立 {len(dirs)} 個預期目錄（空目錄補 .gitkeep；原始資料與產出目錄皆已在 .gitignore 內）")
    return 0


GUIDE = """VinBigData CXR 資產流（由左到右為依賴順序）

  1. Kaggle 競賽資料（18,000 張 DICOM；唯一訓練／評估來源）
     → 競賽頁同意規則 → kaggle competitions download -c vinbigdata-chest-xray-abnormalities-detection
     → 解壓到倉庫根的 vinbigdata-chest-xray-abnormalities-detection/
     ⚠ 授權禁止再散佈：不得 commit、不得轉貼、不得上傳任何鏡像
  2. 外部模型
     → microsoft/rad-dino（MIT）：pip install rad-dino 或用 transformers 直接載入
     → ultralytics（AGPL-3.0）：pip install -r requirements.txt 即含
     → facebook/sam3（gated、非 OSI 授權）：只有要跑 C1 精修 spike 才需要
  3. 衍生檔（PNG／parquet／feature cache）
     → python -m src.data.annotations
     → python -m src.data.preprocess --split all --workers 20
     → python -m src.data.features --split all --batch 96 --loaders 16
     → python -m src.detect.stage1_classifier --threshold recall95
        （預設值是 f1，忘了帶旗標就會把 recall95 的 gate 覆寫掉）
  4. 本專案訓練產出權重
     → 要重現 FINAL 不必重訓：見 models/README.md 自 Hugging Face 取 4 支 .pt
     → 取回後 python scripts/fetch_data.py --verify-only 應顯示 4 支皆 OK
  5. 只驗結果、不跑模型
     → docs/evidence/sub_wbf7_raretta_iou025.csv 可直接上傳 Kaggle 覆核 0.274／0.253"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify-only", action="store_true", help="只驗證本機現有檔案的大小與 SHA256")
    g.add_argument("--list", action="store_true", help="列出 MANIFEST 全部條目與驗證狀態")
    g.add_argument("--guide", action="store_true", help="印出取得與重建指引")
    g.add_argument("--mkdirs", action="store_true", help="建立預期目錄結構")
    args = ap.parse_args(argv)

    if not MANIFEST_PATH.exists():
        print(f"[FATAL] 找不到 {MANIFEST_PATH}", file=sys.stderr)
        return 2
    man = load_manifest()

    if args.verify_only:
        return cmd_verify(man)
    if getattr(args, "list"):
        return cmd_list(man)
    if args.guide:
        return cmd_guide(man)
    if args.mkdirs:
        return cmd_mkdirs()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
