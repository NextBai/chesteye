# 權重：放在 Hugging Face，不放這個倉

四支 YOLO26l 檢查點合計 **212,278,852 bytes（約 212 MB）**，超出「程式碼倉庫」應有的
體積，而且它們是訓練產出、不是原始資料，因此發佈在 Hugging Face model repo：

**https://huggingface.co/LawrenceBai/vinbigdata-cxr-yolo26l**

（Hugging Face 帳號 `LawrenceBai` 與本倉 GitHub 帳號 `NextBai` 為同一人，下載指令請用前者。）

```bash
pip install -U huggingface_hub
hf download LawrenceBai/vinbigdata-cxr-yolo26l \
    --local-dir . \
    --include "runs/detect/vinbig/**"
python scripts/fetch_data.py --verify-only    # 4 支都應顯示 OK
```

下載後的路徑必須與下表一致（`src/detect/*.py` 與 README 的指令都以這個佈局寫死）：

| 檔案 | bytes | SHA256 | 在 7-way WBF 中的角色 |
|---|---:|---|---|
| `runs/detect/vinbig/yolo26l_imgsz1024-2/weights/best.pt` | 53,068,449 | `a9609fe7078b04a3e87b4940f4904792b0c7c3b79d6603f4bf37602ef51b0960` | base-best（全集，imgsz1024） |
| `runs/detect/vinbig/yolo26l_imgsz1024-2/weights/last.pt` | 53,068,449 | `03a983c83693aaa804f654c6b1b3162192e2a2c001218470da75bf7438a2fd3b` | base-last（epoch 異質） |
| `runs/detect/vinbig/rare_finetune/weights/best.pt` | 53,062,433 | `b0dccbd1dc4a3df9ab2a61c9a40a93fd6e1be06c4b1bc21bd3ab0820b0e94caf` | rare（R11–R17 子集，資料異質） |
| `runs/detect/vinbig/aortic_specialist/weights/best.pt` | 53,079,521 | `f6bd04eeff7744ce93d6544f0722e55eab8f17d15c66d729d903b6dac83acdf8` | specialist（class 0 & 2） |

Size 與 SHA256 是 2026-12-01 以 `hashlib.sha256()` 直接算自這四個檔案，
不是轉抄文件；`data/MANIFEST.json` 的 `project_weights_not_shipped_here`
是本表的同一份資料的機器可讀版。

## 檢查點規格

- 架構：Ultralytics YOLO26l（CNN，本系統唯一產生 box 的模型）
- 輸入：1024 px；訓練資料：VinBigData 15,000 張 train PNG（本倉不含）
- 訓練環境：Python 3.12、PyTorch 2.11+cu128、bf16、單張 RTX 5090（sm_120）
- 衍生授權：YOLO26 屬 ultralytics（AGPL-3.0），所以這些權重與本倉程式碼同樣以
  **AGPL-3.0** 釋出；原始競賽影像的授權條款**不**因權重釋出而轉移，
  使用者仍需自行同意 Kaggle 競賽規則取得 DICOM。

## FINAL 鏈實際使用的推理參數

四支權重在 FINAL 裡各跑幾條推論、帶什麼旗標，完整 run order 見
[`../docs/reproduction.md`](../docs/reproduction.md) §FINAL 鏈；此處只留操作點，
因為「參數」與「順序」混寫是這條鏈最容易被抄錯的地方：

- 七條 `src.detect.yolo_infer` 一律 `--conf 0.005`（`--imgsz 1024` 沿用預設），
  異質性來自訓練子集 × 檢查點世系（best／last）× 推論視圖（end2end／NMS+TTA）。
- 提交檔端 `src.detect.wbf_ensemble --iou 0.25`。這個 0.25 是**覆寫**，
  腳本預設是 0.55；0.55 屬於 GT 端（多醫師標註融合），兩者無關。
- `--threshold recall95` 的 Stage-1 gate 必須在七條之前先寫好
  `data/processed/meta/stage1_threshold.json`，否則整條鏈跑在 f1 gate 上。

## 不含的東西

- 任何 DICOM／PNG 影像（授權禁止再散佈）
- 已證偽實驗的權重（raddino_fuse、imgsz1280_b1、seed123）——留存資產中已判定不隨
  成果保留，避免誤用