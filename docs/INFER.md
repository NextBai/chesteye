# 推理與輸出格式

本倉有兩條推理路徑：**單張示範**（看模型輸出長什麼樣）與**批量提交**（產生 Kaggle
Submission）。兩者共用同一套座標與格式契約，差別只在有沒有套上 Full-chain 的後處理。

## 1. 輸出格式契約（PredictionString）

一個 image_id 對應一串以空白分隔的 token，**每 6 個 token 一個偵測框**：

```
class_id  confidence  x_min  y_min  x_max  y_max      ← 座標為「原圖像素」
```

無異常的圖輸出佔位列，內容固定是：

```
14 1 0 0 1 1
```

這個格式在 `src/detect/prediction_string.py` 是**單一定義來源**（`parse()` / `render()` /
`NO_FINDING_ROW`）。之前它被複製貼上在 `yolo_infer`、`rerank`、`specialist_merge`
與兩個測試裡共 6 處，任何一處漂移都會產生 Kaggle 判 0 分的提交檔，所以收攏成一支模組，
並由 `tests/test_inference_contract.py` 釘住。

座標空間是最重要的實作細節：**必須是原圖像素**。ultralytics 會把 `r.boxes.xyxy`
自動換算回 `orig_shape`，Kaggle 也是以原圖像素計分（`train.csv` 的框就是原圖像素）。
曾有版本把框乘上 1024 canvas 再輸出，全部擠進左上角，IoU 全面掉到 0.4 以下——
LB **0.06**。完整說明見 [`negative-results.md`](negative-results.md) §7。

提交檔本身是兩欄 CSV：`ImageId`、`PredictionString`，3,000 列（一張不漏）。
隨附的真實成品 `docs/evidence/sub_wbf7_raretta_iou025.csv` 可拿去比對：
3,000 列中 1,001 列有框、1,999 列是佔位，共 37,971 個框（實測值見
[`results.md`](results.md) §5）。

## 2. 單張示範：`infer_one.py`

倉根的一檔式入口，**沒有 CLI 參數**——直接改檔案上方的四個常數再執行：

```python
IMAGE_PATH = "data/processed/png/test/<image_id>.png"
WEIGHTS    = "runs/detect/vinbig/yolo26l_imgsz1024-2/weights/best.pt"
CONF, IOU, IMGSZ = 0.2, 0.5, 1024
```

```bash
python infer_one.py
```

前置條件：(a) 已依 `scripts/fetch_data.py --guide` 把競賽資料轉成 PNG（本倉不含影像），
(b) 已依 `models/README.md` 從 Hugging Face 取回權重。需要 GPU（torch + bf16）。

輸出是一張表的列印：類別名、信心、原圖像素座標，最後列出所有找到的類別名；
若一無所獲則印 `No abnormalities detected (No-finding)`。

**刻意不包含**的步驟：RAD-DINO Stage-1 gate、14 類 re-rank、Aortic specialist 置換。
那三個都是「3,000 張提交檔層級的批次後處理」，不是單張圖像的判斷——gate 的價值在於
用一個門檻決定整張圖要不要跑偵測器，re-rank 則依賴跨類分數的相對順序。單張要跑完整
鏈請改用下一節的批量指令加 `--limit`，或直接從 CSV 取一列解讀。

## 3. 批量提交：`src.detect.yolo_infer`

```bash
python -m src.detect.yolo_infer --weights <best.pt> --conf 0.005 --out sub_base.csv
```

| 旗標 | 預設 | 說明 |
|---|---|---|
| `--weights` | **必填** | 要推論的 `.pt` |
| `--conf` | 0.2 | FINAL 鏈一律用 **0.005**（低信心門檻把候選留給 WBF 融合，見 results §4） |
| `--iou` | 0.5 | NMS IoU（僅 NMS 頭有意義） |
| `--imgsz` | 1024 | 需與訓練 imgsz 一致；1280 在 32 GB 上會 OOM |
| `--max-det` | 50 | 單張上限 |
| `--device` | 0 | 單張卡（本專案無 DDP） |
| `--end2end` / `--no-end2end` | `--end2end` | 無 NMS 的 one-to-one 頭；`--augment` 會自動切成 NMS 頭 |
| `--augment` | 關閉 | TTA（多尺度＋水平翻轉），強制 `--no-end2end` |
| `--no-gate` | 關閉（即預設**啟用** gate） | 關掉 Stage-1 硬門檻，對全部影像跑 YOLO |
| `--limit` | 全量 | 只跑前 N 張，除錯用 |
| `--out` | 內建檔名 | 輸出 CSV 路徑 |

### Gate 在此如何介入

推論是兩段式：先由 RAD-DINO Stage-1 any-finding 分類器（AUC 0.982）判斷這張圖有沒有
異常；判定無異常就直接寫佔位列、**跳過 YOLO**。這樣可以避免在約 70% 無異常的 test 影像
上製造純誤檢。RAD-DINO 在這裡只是篩選器，永遠不產生框（凍結 CAM 的定位 IoU 0.335
低於 0.4 的計分門檻，證據見 [`architecture.md`](architecture.md) §2）。

gate 的門檻來自 `data/processed/meta/stage1_threshold.json`。這裡有一個**必須記住**的
陷阱：`stage1_classifier` 的預設模式是 `f1`，而 FINAL 用的是 `recall95`，所以跑管線時
一定要帶 `--threshold recall95`，否則會被靜默覆寫（後果見 [`results.md`](results.md) §6）。
`yolo_infer` 端另有快取指紋（`stage1_test_cache_meta.json` 記錄 mode 與 threshold），
threshold 改變時會自動重算 test gate，不會沿用過期的快取。

### 信心大於 1 是正常的

單支模型的輸出信心永遠在 0–1。但 7-way WBF 是**跨模型加總**信心，融合後的值可以超過 1
（隨附提交檔實測有 79 個框 >1，最大 1.5405）。這對 AP 排序無害（排序只看相對大小），
但如果你的下游程式假設 conf≤1（例如直接拿去當機率顯示），請自行截斷或改做歸一化，
並在使用前確認這一點（[`results.md`](results.md) §5.1）。

## 4. 從權重重現 FINAL（不必重訓）

四支權重取回後，七條推論指令加一條融合指令就能還原 0.274 那份提交檔；
完整可複製的指令區塊在 [`reproduction.md`](reproduction.md) §FINAL 鏈。
融合端用 `src/detect/wbf_ensemble.py`（`--iou 0.25`，注意這與 `config.WBF_IOU_THR=0.55`
的**標註融合**閾值是兩件事，一個用在 GT，一個用在提交檔整合）。

## 5. 驗證你的輸出（不需要 Kaggle 帳號）

拿到自己的 CSV 後，至少檢查這四項，任何一項不對都別上傳：

1. 列數 3,000、欄位名 `ImageId,PredictionString`，且 `ImageId` 與 `sample_submission.csv` 完全一致（順序也別改）。
2. 每列 token 總數是 6 的倍數；佔位列逐字等於 `14 1 0 0 1 1`。
3. 所有座標非負且 `x_max > x_min`、`y_max > y_min`，並落在該圖的原圖尺寸內。
4. `class_id` 全在 0–14 之間（出 14 的佔位之外不該出現 14）。

隨附證據檔可用 `python scripts/fetch_data.py --verify-only` 驗 SHA256
（`157c0c99…af2bda`，1,480,716 bytes）；比對自己的輸出請用同樣的解析器：

```bash
python -c "from src.detect.prediction_string import parse; \
import pandas as pd; d=pd.read_csv('docs/evidence/sub_wbf7_raretta_iou025.csv'); \
print(len(d), sum(len(parse(s)) for s in d.PredictionString))"
```

預期輸出 `3000 37971`——這是本倉實測過、也寫在 `data/MANIFEST.json` 的數字。
