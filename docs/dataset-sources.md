# 資料來源、組成與授權

本倉**不含任何影像**。這份文件說明資料從哪裡來、長什麼樣、可以用到什麼程度，
以及要自己重建時該做什麼。單一事實來源是 `data/MANIFEST.json`（本文件是它的可讀版本，
兩者若有出入以 MANIFEST 為準，並請回報）。

## 1. 唯一資料來源

| 項目 | 值 |
|---|---|
| 名稱 | VinBigData Chest X-ray Abnormalities Detection |
| 平台 | Kaggle competition `vinbigdata-chest-xray-abnormalities-detection` |
| 首頁 | https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection |
| 頁面標示容量 | 205.96 GB（格式 dicom, csv） |
| 影像總數 | 18,000 張（train 15,000／test 3,000） |
| 來歷 | 越南醫療機構的去識別化胸部 X 光；建置流程出自 VinDr-CXR 論文的資料描述 |
| 授權 | Kaggle Competition Rules（競賽條款，非 OSI 軟體授權） |
| 查核 | 2026-12-01 實際開頁讀取規則與來源頁，`url_verified=true`／`license_verified=true` |

訓練與評估**只**用這個競賽的資料；本倉所有分數都由它產生，沒有混入外部 CXR 資料集。

## 2. 組成與檔名約定

```
vinbigdata-chest-xray-abnormalities-detection/    ← 你自行下載，本倉 .gitignore
  train.csv                                       ← 每個 object 一列，10 欄
  sample_submission.csv                           ← 3,000 列，PredictionString 範本
  train/*.dicom                                   ← 15,000 張
  test/*.dicom                                    ← 3,000 張
```

影像副檔名是 `.dicom`（不是 `.dcm`），檔名為 32 位十六進位 image_id。
`src/config.py` 的 `dicom_path()` 以此約定寫死，改了會全線找不到檔案。

DICOM 並非一律同一種像素表達：本管線的正規化步驟處理了 `MONOCHROME1`（需反相）
與 VOI LUT 差異，再做百分位裁剪與 CLAHE，輸出原生解析度的三通道 PNG
（常數：clip 1–99 百分位、CLAHE clip limit 2.0、tile grid 8×8，見 `src/config.py`）。
實測的原生尺寸約 2836×2336，屬高解析度影像——這也是 imgsz 對小病灶的影響值得單獨
討論的原因（[`architecture.md`](architecture.md) §4.2）。

## 3. 標註結構：多標註者是本專案的第一個難題

`train.csv` 的每一列是**一個 object**，同一張圖可能有多列；更重要的是同一張圖會由
多位放射科醫師各別標註（`class_id`、`score`、`x_min/y_min/x_max/y_max`，原生像素）。
這代表 ground truth 本身帶有不一致，而 Kaggle 的計分是把多醫師標註合併成 GT 的。

本倉的對應做法（`src/data/annotations.py`）：

| 產出 | 內容 |
|---|---|
| `data/processed/meta/fused_boxes.parquet` | 24,786 個融合框（多醫師 WBF，原生像素座標） |
| `data/processed/meta/image_meta.parquet` | 15,000 列圖層資訊，其中 4,394 張有異常（29.3%） |

融合用的閾值常數在 `src/config.py`（`WBF_IOU_THR = 0.55`、`WBF_SKIP_BOX_THR = 0.0`）。

類別 0–13 為異常類別，14 為「No finding」。**class 14 沒有 GT 框**，所以那
1,999 張無異常圖在提交檔中要寫佔位列（`14 1 0 0 1 1`）——這是本專案最容易寫錯
的一條格式契約，完整說明在 [`INFER.md`](INFER.md)。

14 個異常類別的名稱來自 `src/config.py` 的 `CLASS_NAMES`，與競賽頁的類別列表一致：
Aortic enlargement、Atelectasis、Calcification、Cardiomegaly、Consolidation、ILD、
Infiltration、Lung Opacity、Nodule/Mass、Other lesion、Pleural effusion、
Pleural thickening、Pneumothorax、Pulmonary fibrosis。

類別極度不平衡，且是**框層度**的不平衡：本倉記錄的兩端是 Pneumothorax 133 框對
Pleural thickening 4,202 框（約 31.6 倍，寫在 `src/detect/yolo_train.py` 的增強策略
註解裡，也是 `cls_pw=0.5` 這個設定的理由）。逐類預測分佈的**實測值**（可從隨附提交檔
算出）見 [`results.md`](results.md) §5；GT 端因為不隨附 `fused_boxes.parquet`，
屬於可自行重建的 C 級數字。

## 4. 授權：可以做的與不可以做的

競賽規則原文（`MANIFEST.json` 的 `redistribution` 欄）：

> You agree not to transmit, duplicate, publish, redistribute or otherwise
> provide or make available the Competition Data to any party not participating
> in the Competition.

由此直接推出本倉的四條硬性處置：

1. DICOM 不進 git、不上 Hugging Face、不建鏡像。
2. 由 DICOM 衍生的 PNG 與 RAD-DINO feature cache 一律不隨倉附上（它們仍是競賽資料的衍生品）。
3. 訓練權重放在 Hugging Face——那是訓練產出而非資料本身，但這是**有判斷成分的決定**，
   說明見 [`LICENSE_AND_ATTRIBUTION.md`](LICENSE_AND_ATTRIBUTION.md) §4。
4. `scripts/fetch_data.py` 只印指令與做本機驗證，不代跑下載。

規則另一面也同樣重要：Public Code Sharing 條款**允許**公開衍生程式碼，並要求以
OSI 認可授權釋出。本倉的 AGPL-3.0 就是為了同時滿足這一條（以及 Ultralytics 的上游
授權）而選的。

授權層次的精確說法：資料創建者對外另有其釋出條款，但對參賽者而言拘束力較強的是
競賽規則；`MANIFEST.json` 因此把 `license` 記為「Kaggle Competition Rules」、
`license_osi_approved` 記為 `false`（該欄語意是「是否屬開放授權」，OSI 清單本身只管軟體）。
若你要在本倉之外使用影像，請直接向資料來源與競賽規則確認，別拿本倉文件當依據。

## 5. 取得與重建

```bash
# 1) 在競賽頁同意規則，然後用 kaggle CLI 自行下載（本倉不代跑）
kaggle competitions download -c vinbigdata-chest-xray-abnormalities-detection

# 2) 建立本倉預期的目錄結構
python scripts/fetch_data.py --mkdirs

# 3) 逐條重跑管線（含時間量與已知陷阱）
#    見 reproduction.md 的 run order

# 其他指令
python scripts/fetch_data.py --guide     # 取得順序與授權提醒
python scripts/fetch_data.py --list      # 全部來源、授權、查核狀態
python scripts/fetch_data.py --verify-only   # 比對權重／證據檔 SHA256
```

`--verify-only` 對四支權重會顯示 `missing`，那是正常的（它們在 Hugging Face，
取回方式見 `models/README.md`）；放回原路徑後重跑應該四支全 OK，加上隨附證據檔共 5 筆。

## 6. 引用

建議照 `MANIFEST.json` 的 `citation` 欄引用：

> VinBigData. VinBigData Chest X-ray Abnormalities Detection. Kaggle.
> https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection

發布年份本倉不自行推斷——競賽頁提供作者建議的引用格式，請以該頁為準。
外部模型的論文與授權出處（含一處**已修正的引用錯誤**：RAD-DINO 論文的 arXiv 編號）
記錄在 `MANIFEST.json` 的 `external_models[]`，查核方式也寫在同一欄。

## 7. 醫學倫理邊界

來源影像是去識別化的研究資料，本倉**不嘗試**也**不應該**還原任何病人身分。
本專案是競賽研究，輸出不得作為臨床診斷依據（[`LICENSE_AND_ATTRIBUTION.md`](LICENSE_AND_ATTRIBUTION.md) §6）。
