# 資料與權重為什麼不在這個目錄裡

這個倉庫刻意**不包含**任何影像、特徵快取或訓練權重。三個原因：

1. **授權**：唯一資料來源是 Kaggle 競賽 `vinbigdata-chest-xray-abnormalities-detection`。
   競賽規則明文要求參賽者不得將 Competition Data 傳輸、複製或提供給未參賽的第三方
   （原文與查核日期見 `MANIFEST.json` 的 `redistribution` 欄）。因此 18,000 張 DICOM
   與其衍生的 PNG、feature cache 一律不進 git，也不放 Hugging Face。
2. **體積**：競賽頁標示 205.96 GB，本倉全部程式碼加文件不到 1 MB。
3. **可重建**：所有衍生檔都由 `src/` 內的腳本從原始 DICOM 產生，且步驟冪等可續跑。

## 該目錄結構長什麼樣（取得與重建之後）

```
vinbigdata-chest-xray-abnormalities-detection/   # 你自行下載，gitignore
  train.csv  sample_submission.csv
  train/*.dicom  test/*.dicom
data/                                            # 全部 gitignore，由腳本重建
  processed/png/{train,test}/{image_id}.png      # src.data.preprocess
  processed/meta/fused_boxes.parquet             # src.data.annotations（24,786 框）
  processed/meta/image_meta.parquet              # src.data.annotations（15,000 列）
  processed/meta/stage1_*.json|parquet           # src.detect.stage1_classifier
  features/{train,test}/{image_id}.npy           # src.data.features（1369×768 fp16）
runs/detect/vinbig/…/weights/*.pt                # 自 Hugging Face 取回，見 ../models/README.md
```

## 指令

```bash
python scripts/fetch_data.py --guide        # 取得順序與授權提醒
python scripts/fetch_data.py --list         # 全部來源、授權與查核狀態
python scripts/fetch_data.py --mkdirs       # 建立預期目錄
python scripts/fetch_data.py --verify-only  # 比對權重／證據檔 SHA256
```

`MANIFEST.json` 是這些答案的單一來源；每一筆都帶 `url_verified`／`license_verified`，
`true` 代表 2026-12-01 實際開頁讀過，`false` 代表只有留存記錄、尚未查核。
