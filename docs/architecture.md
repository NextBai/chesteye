# 架構

## 1. 硬約束決定了 shape

這個系統不是先選架構再找資料，而是被兩條外部約束框出來的：

| 約束 | 內容 | 對架構的影響 |
|---|---|---|
| **三模型約束** | 只允許 YOLO26、RAD-DINO、SAM3 三個模型 | 不能引入第二種偵測器架構 → 集成只能在**同一架構**的多個子模型之間做 |
| **資料約束** | 訓練只能用競賽提供的 15,000 張標註影像 | 不能用 NIH ChestX-ray14 等外部 CXR 資料做監督式預訓練 → 稀有類只能靠資料重權重與子集微調補 |
| **授權約束** | 原始 DICOM 禁止再散佈 | 交付只能給「取得腳本＋MANIFEST」，不能給資料 |

第一條約束的直接後果就是本專案的核心貢獻：**同架構異質子模型集成**。既然不能換
偵測器，就必須在同一個 YOLO26l 上製造「真的不一樣」的預測分布。第二條約束讓
「多訓練一點」不成立，只好往標註者結構（R11–R17 稀有標註者）與類別子集
（class 0 & 2）找差異。

## 2. 三級級聯與各自的許可動作

```
DICOM (15,000 train / 3,000 test)
  │
  ├─ src/data/dicom_io.py    pydicom → VOI LUT → MONOCHROME1 反相 → 1–99% clip → uint8 → CLAHE → 3ch
  ├─ src/data/preprocess.py  → data/processed/png/{split}/{id}.png（原生解析度、無損）
  ├─ src/data/annotations.py → 17 位放射科醫師的多重框用 WBF(iou 0.55) 融成單一 GT
  │                            fused_boxes.parquet（24,786 框）＋ image_meta.parquet
  └─ src/data/features.py    → RAD-DINO 凍結 patch tokens (37×37, 768) float16 cache
                                （丟掉 CLS，改全 patch 均值池化當全圖表徵）

推理鏈（test 3,000 張）：
  Stage-1 閘門  p(find|x) ≥ τ ?   ── 0 ─→ "14 1 0 0 1 1"（佔位列，跳過 YOLO）
                     │ 1
                     ▼
  Stage-2 偵測  YOLO26l（唯一產生 box 的模型）→ 7 支子模型
                     │
                     ▼
  Stage-3 融合  WBF(iou 0.25) → PredictionString CSV
```

**誰可以做什麼**是本倉最重要的設計紀律：

| 模型 | 允許的角色 | 禁止的角色 | 實測依據 |
|---|---|---|---|
| RAD-DINO（凍結） | 影像級語義：any-finding 閘門、14 類先驗 | **產生 box**、參與幾何後處理 | CAM IoU@0.5 = 0.3348 < 評分閾值 0.4；patch AP 僅 0.6538 |
| YOLO26l（CNN） | 空間定位：box、類別、信心 | — | 唯一進入 FINAL 的框來源 |
| SAM3 | （延後）遮罩邊界精修 | 直接當成偵測器 | 未經醫學微調的遮罩精修 priv 0.153，破壞已準確的框 |

凍結基礎模型「判得準但指不準」是這級分工的全部理由：影像級 AUC 0.9820 與
CAM IoU 0.335 同時成立，說明自監督表徵承載的是全域語義而非空間精度。強迫它兼任
定位，就得付出被 0.4 閾值淘汰的代價。

## 3. 模組職責

| 檔 | 職責 | 關鍵契約 |
|---|---|---|
| `src/config.py` | 路徑與常數的單一來源 | `NUM_CLASSES=14`、`NO_FINDING_ID=14`、`WBF_IOU_THR=0.55`、`RADDINO_*`、`SEED=0` |
| `src/data/dicom_io.py` | DICOM → 正規化 RGB（原生解析度） | VOI LUT 必須套用；MONOCHROME1 反相；輸出附原生灰階 shape 供框座標換算 |
| `src/data/preprocess.py` | 批次 DICOM → PNG | 多行程、可中斷重跑；已存在即跳過 |
| `src/data/annotations.py` | 多標註者 → 單一 GT | 每位醫師視為集成中的一個「模型」，WBF `iou=0.55`；`score` 即醫師間一致性（1.0＝全體一致） |
| `src/data/features.py` | PNG → RAD-DINO patch cache | `(1369, 768)` float16；丟 CLS；cv2 重實作 transform 與 HF processor 數值等價，吞吐 8 → ~100 img/s |
| `src/data/features_dataset.py` | cache 的重用層（FeatureStore / ImageFeatures） | 讓 5 折 CV 不必每折重讀磁碟 |
| `src/detect/stage1_classifier.py` | any-finding 二元分類（凍結特徵＋線性） | `--threshold`  choices 為 `f1` / `recall95`，**預設 f1**；寫 `stage1_threshold.json` 作為操作點紀錄 |
| `src/detect/yolo_export.py` | fused GT → YOLO label 檔 | `SEED=42`（與 `config.SEED=0` 刻意分歧）；80/20 分層切分；影像是 **hardlink** 進 `images/` 以符合 ultralytics 的 `img2label_paths` 規則；只有含病灶圖進入訓練 |
| `src/detect/yolo_train.py` | YOLO26l 微調 | `cls_pw=0.5`、`copy_paste=0.1`、`close_mosaic=10`；batch 依 imgsz（1024→8、1280→4）；`--frozen-bn` 每 batch 把全部 BatchNorm2d 設 eval；`--nbs` 用梯度累積補回有效 batch |
| `src/detect/yolo_infer.py` | 推理 → Kaggle CSV | 座標輸出為**原圖像素**（不是 canvas 投影）；`--augment` 會強制 `end2end=False`；逐張 predict 而非批次（高解析 CXR 批次會 OOM） |
| `src/detect/prediction_string.py` | CSV 格式的唯一實作來源 | `NO_FINDING_ROW = "14 1 0 0 1 1"`；6-token 切片只寫在這一個地方 |
| `src/detect/rerank.py` | 信心重排序（不動幾何） | `new_conf = conf × p(cls)^α`，α 預設 0.1；`--no-gate` 輸出走軟閘門 β1/β2 |
| `src/detect/specialist_merge.py` | 專家輸出覆寫 | 只換 class 0（class 2 丟棄）——這是第 3 名的原始配方 |
| `src/detect/wbf_ensemble.py` | 跨子模型融合 | `--iou` 預設 0.55（融合 GT 用）；FINAL 推理端融合用 **0.25**；`max_det=50` |
| `src/detect/raddino_fuse.py` | 凍結 ViT 以 residual-add 注入 YOLO neck（Path B，已證偽） | `gamma=0` 初始化＝步 0 時精確等於 baseline，下行有界；保留供後續嘗試 |
| `src/detect/sam3_refine.py` | SAM3 遮罩 → tight bbox（已證偽、gated 模型） | 需先同意授權並 `huggingface-cli login` |
| `src/eval/val_drift.py` | 獨立驗證集 mAP@0.4，GT 用**原始 train.csv** | 打破「用訓練標註評估自己」的循環 |
| `src/eval/probe_*.py` | 特徵品質、patch 定位、letterbox 閘門診斷 | 決策前的探針，不產提交 |

## 4. 兩個訓練側的關鍵設計

### 4.1 為什麼 val mAP 不能拿來選模型

ultralytics 訓練輸出的 mAP@0.5 = 0.3507（baseline）用的是
`fused_boxes.parquet` 當 GT——而那正是模型被訓練去預測的標註本身。這是自評循環，
數值被膨脹（訓練端 0.3507 對應不到任何一個排行榜分數）。`src/eval/val_drift.py`
改以**原始多標註 `train.csv` 框**當 GT，用競賽同一支指標（VOC 2010 all-points
mAP@IoU>0.4）重算，得到 val ≈ **0.1993**，與私榜 0.199 對齊。選模只看這個數與私榜。

同理，`aortic_specialist` 的 val mAP@0.5 高到 0.4795，但它的驗證集只有 31 張圖／
61 框、只涵蓋兩類——這個數字不能外推，也不曾被外推過。

### 4.2 BatchNorm 是小資料微調的真正變數

`--frozen-bn` 的實作是 `on_train_batch_start` 回呼，每 batch 把整個網路的
BatchNorm2d 設成 eval。ultralytics 內建的 `_model_train` 只在每個 epoch 跑一次、
且只處理 `freeze` 指定的層，所以不夠用。

這裡有一條必須記住的教訓：imgsz1280 那次失敗（LB 0.180 vs 0.205）**不能歸給解析度**。
因為 OOM 把 batch 從 8 降到 4，BN 統計量變噪，同時又疊了 frozen BN——兩個變數混在一起，
而且當時回報的 mAP 0.382 相對 val_drift 0.1993 是膨脹值。所以該分支的結論是
「實驗受汙染、解析度影響仍是開放問題」，而不是「1280 比較差」。`--nbs`（梯度累積）
就是為了在必須降 batch 時把 BN 噪聲這個變數控制回來。

## 5. 契約：程式碼為權威來源

文件會過期，程式碼不會（在同一個 commit 裡）。以下值以 `src/` 為準，並由
`tests/test_contract_constants.py` 釘死；改動其中任何一個都會讓測試亮紅燈，強迫你
同時更新文件：

| 常數 | 值 | 位置 |
|---|---|---|
| `NUM_CLASSES` / `NO_FINDING_ID` | 14 / 14 | `src/config.py` |
| `WBF_IOU_THR`（GT 融合） | 0.55（同時是 `wbf_ensemble` 的 CLI 預設） | `src/config.py`、`src/detect/wbf_ensemble.py` |
| FINAL 提交端融合的 `--iou` | 0.25（**覆寫**，非預設；與 GT 端無關） | [reproduction.md](reproduction.md) §FINAL 鏈 |
| `RADDINO_FEAT_DIM` / `PATCH_GRID` / `NUM_PATCHES` / `SEQ_LEN` | 768 / 37 / 1369 / 1370 | `src/config.py` |
| `RADDINO_INPUT_SIZE` / `MEAN` / `STD` | 518 / 0.5307 / 0.2583 | `src/config.py`（2026-06-24 由 `AutoImageProcessor` 實查，非憑記憶） |
| `CLIP_LOW_PCT` / `CLIP_HIGH_PCT` / `CLAHE_CLIP_LIMIT` / `TILE_GRID` | 1.0 / 99.0 / 2.0 / (8, 8) | `src/config.py` |
| `config.SEED` vs `yolo_export.SEED` | 0 vs **42**（刻意分歧） | 見 `src/config.py` 註解；公開的 80/20 切分與下游所有 LB 數字都誕生於 42 |
| `RARE_RADS` | R11–R17（7 位） | `src/detect/yolo_export.py` |
| 推理預設 `--conf` / `--iou` / `--imgsz` / `--max-det` | 0.2 / 0.5 / 1024 / 50 | `src/detect/yolo_infer.py` |
| FINAL 實際使用的推理參數 | `--conf 0.005 --iou 0.25 --imgsz 1024`，七支皆同 | `models/README.md`、[reproduction.md](reproduction.md) |
| `rerank --alpha` | 0.1 | `src/detect/rerank.py` |
| `stage1 --threshold` 預設 | `f1`（**不是** recall95） | `src/detect/stage1_classifier.py` |

## 6. 邊界：不在 FINAL 裡的東西

| 項目 | 狀態 | 原因 |
|---|---|---|
| SAM3 遮罩精修 | 程式碼保留、未進入鏈 | 實測 priv 0.153；且主要瓶頸是召回而非邊界精度 |
| RAD-DINO → YOLO neck 融合（Path B） | 程式碼保留、未產出檢查點 | 異質特徵空間不對齊導致收斂被毒化 |
| 第二偵測器架構（DEIMv2 等） | 明確不採用 | 違反三模型約束；即使分數相近也不取 |
| `raddino_fuse`／`imgsz1280_b1`／`seed123` 權重 | 不隨成果留存 | 已證偽，留著只會被誤用 |
| `docs/figs/` 19 張圖、`docs/paper.md` | 不進倉 | 論文與產圖屬工作過程產物；倉內用 `.mmd` 藍圖與文件取代 |

## 7. 三張藍圖

| 檔 | 內容 |
|---|---|
| `docs/cascade_blueprint.mmd` | 三模型級聯總圖，含「SAM3 延後」的虛線路徑 |
| `docs/breakthrough_blueprint.mmd` | 0.222 → 0.274 的七路 WBF 鏈與軟校準式 |
| `docs/pathb_raddino_backbone.mmd` | Path B 的抉擇 tree（含風險點 R1–R4）與探針閘門 |
