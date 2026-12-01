# VinBigData 胸腔 X 光異常偵測 — 三模型級聯與 7-way WBF 集成

[![CI](https://github.com/NextBai/vinbigdata-cxr-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/NextBai/vinbigdata-cxr-detection/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Model](https://img.shields.io/badge/🤗-model-yellow)](https://huggingface.co/LawrenceBai/vinbigdata-cxr-yolo26l)
[![Results board](https://img.shields.io/badge/HF%20Space-results__board-orange)](https://huggingface.co/spaces/LawrenceBai/vinbigdata-results)

> 一個**只做偵測**（框＋類別＋信心）的醫學影像管線：在 Kaggle *VinBigData Chest X-ray
> Abnormalities Detection* 上用**單一偵測器架構**的限制條件，靠異質性集成把
> mAP@IoU>0.4 從 0.222 推到 **私榜 0.274／公榜 0.253**。

> **零安裝速覽**：成績鏈、逐類實測、提交檔校驗碼與證偽清單都整理成中英可切換的純靜態結果板，
> 託管在 Hugging Face 的免費 **Static** Space（Gradio／Docker Space 的免費 CPU 額度需要 PRO，
> 故選零依賴的靜態方案）：<https://huggingface.co/spaces/LawrenceBai/vinbigdata-results>。
> 權重在 <https://huggingface.co/LawrenceBai/vinbigdata-cxr-yolo26l>。
> GitHub 帳號是 `NextBai`、Hugging Face 帳號是 `LawrenceBai`，同一人的兩套身分。

[繁體](README.md) | [English](README.en.md)

```
私榜 0.274 / 公榜 0.253   ← 本倉附提交檔，可自行覆核
單偵測器基線 0.222         ← 集成的淨增益 +0.052（+23%）
第一名 0.314               ← 需異質偵測器集成，被三模型約束擋住（差距 −0.040）
```

---

## 這個專案在做什麼

給一張胸腔 X 光，輸出「有哪些異常、在哪裡、多有信心」。計分用 PASCAL VOC 2010
all-points **mAP @ IoU > 0.4**，只計 class 0–13；class 14「No finding」沒有 GT 框，
所以那 1,999 張圖要輸出佔位列。

三層結構，職責嚴格分開：

| 層 | 模型 | 只做 | 不做 |
|---|---|---|---|
| Gate | RAD-DINO（凍結特徵 + 線性分類） | 判斷這張圖有沒有異常 | 從不產生 box |
| Detect | YOLO26l（CNN） | 產生 box、類別、信心 | — |
| Refine | SAM3 | （延後，未進入 FINAL 鏈） | — |

FINAL 是 **7 支異質 YOLO26l 子模型的 Weighted Box Fusion**，異質性來自三個正交軸：

```
訓練子集（全集 / R11–R17 稀有標註者 / class 0&2 專家）
   × 檢查點世系（best / last）
      × 推論視圖（end2end 頭 / NMS+TTA 頭）
```

## 成績是怎麼累積上來的

| 階段 | 配置 | 私榜 | 公榜 |
|---|---|---:|---:|
| 0 | recall95 gate 單偵測器 | 0.222 | 0.209 |
| 1 | 3-way WBF，iou 0.25 | 0.244 | 0.233 |
| 2 | ＋ conf 0.05→0.005 | 0.251 | 0.236 |
| 3 | ＋ base-last（epoch 異質） | 0.262 | 0.245 |
| 4 | ＋ base-TTA（多視圖） | 0.267 | 0.249 |
| 5 | ＋ base-last-TTA | 0.271 | 0.247 |
| **6** | **＋ rare-TTA = FINAL** | **0.274** | **0.253** |

完整數字、逐類實測與反例見 [docs/results.md](docs/results.md)；
**做錯方向的實驗也全部留檔**見 [docs/negative-results.md](docs/negative-results.md)。

## 最重要的一條教訓

這個專案差點把「公榜 0.247／私榜 0.207」當成成果發布。那條 f1-gate 鏈在公榜比
recall95 基線高 +0.038，私榜卻**退** 0.015：

```
鏈上每一 hop 的公榜增益   +0.002 → +0.020 → +0.027
鏈上每一 hop 的私榜增益   −0.024 → −0.020 → −0.015
pub/priv gap              0.006 → 0.040（放大 6.7 倍）
```

公榜只有 3,000 張中的一小部分，用它選模型就是把雜音當成訊號。本倉所有文件都以
**私榜與獨立驗證集**為準（`src/eval/val_drift.py` 的 val mAP@0.4 ≈ 0.1993，對應的是私榜而非公榜）。

## 快速開始

```bash
git clone https://github.com/NextBai/vinbigdata-cxr-detection.git
cd vinbigdata-cxr-detection
python -m pip install -r requirements-test.txt   # CPU only，跑測試與閘門
python -m pytest                                 # 104 passed, 11 skipped
python tools/repo_hygiene.py && python tools/zh_variant_scan.py
```

要重跑真正的管線（需要 GPU 與競賽資料）：

```bash
python scripts/fetch_data.py --guide      # 取得順序與授權提醒
python scripts/fetch_data.py --mkdirs
# 依指引放入 Kaggle DICOM 後，逐條執行 docs/reproduction.md 的 run order
```

不想跑模型也想驗成果：`docs/evidence/sub_wbf7_raretta_iou025.csv` 就是當初上傳的那份
提交檔（SHA256 `157c0c99…af2bda`，見 `data/MANIFEST.json`），可直接傳 Kaggle 覆核
0.274／0.253。權重在 Hugging Face 的
[`LawrenceBai/vinbigdata-cxr-yolo26l`](https://huggingface.co/LawrenceBai/vinbigdata-cxr-yolo26l)，
下載指令與逐檔 SHA256 見 [models/README.md](models/README.md)；想直接看圖表就到結果板
<https://huggingface.co/spaces/LawrenceBai/vinbigdata-results>。

## 文件地圖

| 檔案 | 內容 |
|---|---|
| [docs/results.md](docs/results.md) | 成績鏈、逐類框數、提交檔實測 |
| [docs/architecture.md](docs/architecture.md) | 級聯設計、每個模組的職責、為什麼 RAD-DINO 不產 box |
| [docs/reproduction.md](docs/reproduction.md) | 環境、run order、七支子模型的確切指令、已知陷阱 |
| [docs/dataset-sources.md](docs/dataset-sources.md) | VinBigData／VinDr-CXR 由來、組成、授權原文 |
| [docs/negative-results.md](docs/negative-results.md) | 證偽清單（帶數字） |
| [docs/INFER.md](docs/INFER.md) | 單張影像推理與輸出格式細節 |
| [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) | 目錄與模組依賴 |
| [docs/LICENSE_AND_ATTRIBUTION.md](docs/LICENSE_AND_ATTRIBUTION.md) | AGPL-3.0、上游授權、歸屬與個人資料政策 |
| `docs/*.mmd` | 三張架構藍圖（含決策與死路標記） |

## 授權與歸屬

- 程式碼：**AGPL-3.0**（本倉的偵測器建立在 Ultralytics YOLO 之上，見
  [docs/LICENSE_AND_ATTRIBUTION.md](docs/LICENSE_AND_ATTRIBUTION.md)）。
- 影像資料**不隨倉附上**：VinBigData 競賽規則明文禁止再散佈，只提供取得腳本與
  `data/MANIFEST.json`。
- 上游模型：RAD-DINO（MIT）、DINOv2（Apache-2.0）、SAM3（自訂條款、gated）。
- 本專案為**單一研究者的獨立研究**，無團隊分工；資料集作者與競賽單位的引用方式見
  `docs/dataset-sources.md`（文中提到其他參賽者時一律以名次稱呼，不列個人識別資訊）。
- 醫學用途提醒：這是競賽研究，**不得**作為臨床診斷依據。

## 系列專案

| 專案 | 主題 | 指標 |
|---|---|---|
| [chest-xray-radlora](https://github.com/NextBai/chest-xray-radlora) | CXR 影像語言模型的參數高效微調 | 分類／報告 |
| [cxr-grounded-report](https://github.com/NextBai/cxr-grounded-report) | 以偵測結果為條件的報告生成 | Grounding |
| [pcb-defect-detection](https://github.com/NextBai/pcb-defect-detection) | PCB 缺陷偵測（小目標＋類不平衡） | mAP |
| [seatrash-marine-debris](https://github.com/NextBai/seatrash-marine-debris) | 海洋廢棄物偵測（多偵測器異質集成） | mAP@50 |
| vinbigdata-cxr-detection | 本倉：醫學偵測 + 單架構集成天花板 | mAP@0.4 |
