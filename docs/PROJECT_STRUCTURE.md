# 專案結構與模組依賴

```
vinbigdata-cxr-detection/
├── README.md / README.en.md         中英雙語入口（同一份內容，不是翻譯註腳）
├── LICENSE                          AGPL-3.0 全文（選用理由見 docs/LICENSE_AND_ATTRIBUTION.md §1）
├── pyproject.toml                   只有 pytest 設定（testpaths / -q / gpu marker），非 packaging 檔
├── requirements.txt                 GPU 訓練環境（torch 2.11+cu128、ultralytics 8.4.83…）
├── requirements-test.txt            CPU-only 最小依賴（無 torch），供 CI 與驗證
├── .gitattributes                   證據 CSV 設 -text（保住 SHA256，見 §5）
├── .github/workflows/ci.yml         CI：CPU 依賴 → compileall → pytest → 三支閘門（Ubuntu 與 Windows 兩個 job）
├── infer_one.py                     單張示範入口（D=0，改常數執行，見 docs/INFER.md §2）
├── data/
│   ├── MANIFEST.json                來源／授權／SHA256 的單一事實來源
│   └── README.md                    為什麼這裡沒有資料
├── docs/                            文件組（見 §4）
├── models/README.md                 Hugging Face 權重表（4 支 .pt 的位元組與 SHA256）
├── scripts/fetch_data.py            資產取得指引與 SHA256 驗證（不代跑下載）
├── src/                             管線原始碼（見 §1）
├── tests/                           CPU-only 單元測試（見 §2）
└── tools/                           三支發布閘門腳本（見 §3）
```

## 1. `src/` 的依賴方向

依賴是單向的：`config` ← `data` ← `detect` ← `eval`。上層可以 import 下層，
反向從不發生，所以 `src/data/` 不知道有任何偵測器存在。

```
src/config.py            路徑、14 類名稱、正規化常數、RAD-DINO 常數、WBF 閾值、SEED
    ↑
src/data/                DICOM → PNG → 標註融合 → 特徵快取（全部不進 git）
    dicom_io.py            單一 DICOM → 正規化 RGB ndarray（VOI LUT、MONOCHROME1 反相、
                           百分位裁剪、CLAHE、3 通道）
    preprocess.py          多工、可續跑的 DICOM → PNG（~22 min / 18,000 張 @20 workers）
    annotations.py         多醫師標註 → WBF 融合框（fused_boxes.parquet、image_meta.parquet）
    features.py            PNG → RAD-DINO patch 特徵 (1369,768) fp16（GPU bf16，~7 min @batch 96）
    features_dataset.py    特徵 reuse 層（FeatureStore／ImageFeatures），讓多個探針共用快取
    ↑
src/detect/              gate → 訓練 → 推論 → 後處理 → 集成
    prediction_string.py   ★ Kaggle 提交格式的單一定義來源（parse／render／NO_FINDING_ROW）
    stage1_classifier.py   Stage-1 any-finding（凍結特徵＋線性）；--threshold recall95|f1
    yolo_export.py         融合框 → YOLO 格式（stratified 80/20，SEED=42；--rare／--specialist）
    yolo_train.py          YOLO26l 微調（CXR 化增強、cls_pw、--frozen-bn、--nbs、--fuse）
    yolo_infer.py          推論 → Submission（gate 篩選、TTA、--no-gate）
    wbf_ensemble.py        多份提交檔 → Weighted Box Fusion（FINAL 的核心）
    rerank.py              14 類 re-rank（new_conf = conf × p(cls)^alpha）
    specialist_merge.py    Aortic 專家模型的 class-0 置換
    raddino_fuse.py        Path B 實驗（凍結 RAD-DINO residual 注入 P5/32）— 已證偽
    sam3_refine.py         C1 spike 數值驗證（SAM3 未進入 FINAL，也不在執行期 import）
    ↑
src/eval/                診斷探針（不產出提交檔）
    probe_features.py        特徵品質：圖層／patch 層／確定性
    probe_raddino_loc.py     RAD-DINO 定位能力（CAM IoU 0.3348 的由來）
    probe_letterbox_gate.py  Path B 的 letterbox 污染偵測
    val_drift.py             獨立驗證集的失真評估（val mAP@0.4 ≈ 0.1993，對應私榜而非公榜）
```

★ 標記的 `prediction_string.py` 是為了消除重複而抽出來的：同一份 6 欄契約與佔位字串
原本散在 6 個地方，任何一處漂移都會讓 Kaggle 判 0 分。

一個**必須維持的架構約束**：`src/detect/*.py` 裡凡需要 torch 的模組都採延遲 import
（在函式內部 import），讓 CPU 環境仍能匯入整個 `src.detect` 套件。`yolo_infer.py`
對 `raddino_fuse` 特別註明了這一點——若在模組層 import，整個 CPU 測試套件與 CI 就壞了。
改動 import 結構前請先跑 `python -c "import src.detect.yolo_infer"` 確認不需要 torch。

## 2. `tests/`：只在 CPU 上跑的契約測試

| 檔案 | 覆蓋 |
|---|---|
| `test_annotations.py` | 多醫師 WBF 融合、座標與類別處理 |
| `test_features_dataset.py` | 特徵快取的讀取／對齊（不觸 GPU） |
| `test_stage1.py` | gate 閾值模式與判定 |
| `test_yolo_export.py` / `test_yolo_export_rare.py` | YOLO 標籤匯出、80/20 分層切分、R11–R17 稀有子集與專家類別過濾（合成 workspace，免本地資料） |
| `test_yolo_infer.py` | 提交檔生成、佔位列、座標空間 |
| `test_rerank.py` | re-rank 公式與 alpha |
| `test_specialist_merge.py` | class-0 置換邊界 |
| `test_yolo_train_frozenbn.py` | FrozenBN 回調的凍結範圍 |
| `test_metric_contract.py` | 提交檔字串的幾何契約：6 欄一組、類別範圍、原圖像素尺度、佔位框永遠進不了 IoU |
| `test_contract_constants.py` | 把 `docs/architecture.md` §5 那張常數表釘在程式碼上（含兩個 `SEED` 的刻意分歧） |
| `test_inference_contract.py` | 推論鏈三條：`src.detect` 不含 torch 也能匯入、佔位列單一來源、gate 快取指紋失效 |
| `test_docs_match_code.py` | 文件聲明的路徑、頭號數字、權重表與旗標鏈逐字對照倉庫實體（用 AST 讀原始碼，不執行 torch） |
| `test_publication_gate.py` | 檔案系統事實：無 DICOM／PNG／權重、證據檔大小與 SHA256、CPU 與 GPU 依賴清單切分 |
| `test_repo_gates.py` | 直接 import §3 那三支閘門，讓違規條目列在 pytest 輸出裡而不是只留在 stdout |
| `test_url_allowlist.py` | 倉裡每個 Markdown 的 GitHub／Hugging Face 連結只能落在自有資產（repo／model／Space）、四條兄弟倉索引或列名上游；純字串前綴比對，不連網 |

測試的設計原則：**不需要 GPU、不需要資料也能跑**。凡涉及 DICOM／PNG／特徵的測試都用
合成的小張量或暫存檔，真的需要本地檔案的則在缺席時 skip 而非 fail。以
`requirements-test.txt` 裝出的乾淨環境跑，分佈是 **105 passed／11 skipped**，11 個 skip
全數與 GPU 無關：10 個是 `test_features_dataset.py` 要讀本地 RAD-DINO 特徵快取（`.npy`
檔，競賽影像的衍生物，不在倉裡也不進倉），1 個是 `test_yolo_train_frozenbn.py` 要碰真實
的 `torch.nn.Module`（CPU 版就夠，但 torch 不在 CPU 清單裡）。skipped 不是債——拿到
特徵快取的那台機器上這些斷言照樣會跑。

兩支 YOLO 匯出測試（`test_yolo_export.py`、`test_yolo_export_rare.py`）2026-12-01 起不再
屬於「要本地資料才跑」那一類：它們在 pytest 的 tmp 目錄自己蓋一套假 workspace（1×1 假
PNG、假 `fused_boxes.parquet`／`image_meta.parquet`、假 `train.csv`），把 `src.config` 的
`PNG_DIR`／`META_DIR`／`OUT`／`TRAIN_CSV` 指過去之後真的執行一次匯出，再驗切分、標籤格式、
hardlink、`data.yaml` 與冪等性。代價是這些斷言證明的是**機制**而非 shipped 資料集的實際
規模（例如 R11–R17 子集到底有幾張圖），後者由 `docs/reproduction.md` 的指令在有資料的
機器上覆核。好處是 clean checkout 與 CI 都確實跑過這段管線，而且完全不碰受授權限制的資料。

`@pytest.mark.gpu` 在 `pyproject.toml` 註冊、由 `tests/conftest.py` 實作成「缺 torch 或缺
CUDA 裝置即 skip」。**目前沒有任何測試帶這個標記**：需要權重與顯卡的驗證留在
`docs/reproduction.md` 的指令裡，由人在有卡的機器上執行；這條規則的用途是讓未來加的
GPU 測試不會拖垮 CI。

## 3. `tools/`：三支發布閘門

| 腳本 | 檢查 |
|---|---|
| `repo_hygiene.py` | 七項：絕對路徑（Windows／POSIX home／Desktop）、死連結、超過 50 MB 的檔案、行尾一致性、憑證形狀字串、應排除內容、Coding Agent 檔 |
| `zh_variant_scan.py` | 掃簡體字形並建議正字（本倉文件以繁體為主，中英術語混合） |
| `path_depth_audit.py` | 審計用 `__file__` 推算倉庫根的寫法是否與檔案實際深度一致（移動檔案後最容易壞的一類 bug） |

三支都以非 0 出口碼表達違規，CI 直接把它們當成步驟跑。`repo_hygiene.py` 有兩個刻意留著
的例外清單：`LINE_ENDING_EXEMPT = {docs/evidence/sub_wbf7_raretta_iou025.csv}` 與
`ALLOWED_ABS_HITS`（目前為空集合）——前者是 §5 的位元組精準問題，後者是預留給
「文件中必須原樣引用的絕對路徑」而尚未需要的口子。

## 4. `docs/`：文件之間的分工

| 檔案 | 只回答這一個問題 |
|---|---|
| `results.md` | 數字是多少、可不可信（A／B／C 三級可溯源分層） |
| `architecture.md` | 為什麼這樣設計（三層級聯、角色權限、契約常數） |
| `negative-results.md` | 做錯方向的實驗學到什麼（帶數字的證偽清單） |
| `reproduction.md` | 怎麼重跑（環境、run order、已知陷阱） |
| `dataset-sources.md` | 資料從哪來、能用做多久（授權原文與硬性處置） |
| `INFER.md` | 輸出怎麼產生、格式契約是什麼 |
| `LICENSE_AND_ATTRIBUTION.md` | 授權與歸屬（含上游查核來源） |
| `PROJECT_STRUCTURE.md` | 本檔：目錄與依賴 |
| `evidence/sub_wbf7_raretta_iou025.csv` | 當初上傳 Kaggle 的那份提交檔（可獨立覆核 0.274／0.253） |
| `cascade_blueprint.mmd` | 三模型級聯藍圖（Mermaid，含決策與死路標記） |
| `breakthrough_blueprint.mmd` | 7-way WBF 突破鏈藍圖 |
| `pathb_raddino_backbone.mmd` | Path B（RAD-DINO 當骨幹）的抉擇與風險藍圖 |

`.mmd` 是純文字流程圖，在 GitHub 上以原始碼閱讀即可；三張圖都帶**決策**與**死路**標記，
不是乾淨的架構圖，而是當下為什麼這樣選的紀錄。

## 5. 不在倉庫裡的東西（以及為什麼）

| 路徑 | 狀態 | 原因 |
|---|---|---|
| `vinbigdata-chest-xray-abnormalities-detection/` | 不入 git | 競賽規則禁止再散布（原文見 `dataset-sources.md` §4） |
| `data/processed/`、`data/features/`、`data/yolo*/` | 不入 git，由腳本重建 | DICOM 衍生品；體積 179 GB 等級 |
| `runs/detect/vinbig/` | 不入 git，放 Hugging Face | 訓練產出，合計 212 MB |
| `docs/paper.md`、`PACKAGING.md` | 不發布 | 論文與打包紀錄留本地（發布門檻） |
| `.claude/`、`CLAUDE.md` | 不發布 | AI 協作的內部檔案，屬工作過程而非成果 |
| `sub_*.csv`（另外 7 支子模型提交檔） | 不發布 | 保留 FINAL 一支作為證據，其餘可由指令重建 |

`docs/evidence/` 那支 CSV 的**位元組精準度**是一條真實的工程約束：SHA256
（`157c0c99…af2bda`）要跟當初上傳的檔案一致，才談得上「可自行覆核」。所以
`.gitattributes` 對它設了 `-text`（不做行尾轉換），`repo_hygiene.py` 也把它列進行尾例外。
若哪天有人重新整理這支檔，`scripts/fetch_data.py --verify-only` 會立刻報
`sha256-mismatch`——那是預期的行為，不是閘門壞了。
