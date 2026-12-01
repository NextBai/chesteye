# 重現指南

分三種重現深度，先選你要哪一種，因為成本差三個數量級：

| 目標 | 需要 | 花費 |
|---|---|---|
| **A. 只驗成果**（不跑模型） | 無 GPU、無資料、無 Kaggle 帳號 | 數秒：驗 SHA256、解析 `docs/evidence/` 提交檔 |
| **B. 重跑推理與集成** | GPU + 資料 + 4 支權重 | 數十分鐘（不必重訓） |
| **C. 完整重訓** | GPU + 資料 | 數小時至十數小時（train 端 wall-clock 未留在隨附紀錄中，故不給估計） |

---

## 1. 環境

```
OS / Python : Windows，Python 3.12（原專案記錄為 3.12.3，裝在全域環境而非 venv）
GPU         : 單張 RTX 5090 32 GB（sm_120，Blackwell）
CPU / 磁碟   : Intel Core Ultra 9 285（24 核），NVMe
```

```bash
python -m pip install -r requirements.txt      # 含 torch 2.11.0+cu128（--extra-index-url 已寫在檔首）
```

`requirements.txt` 是**原訓練環境的鎖定版**（torch/torchvision/ultralytics/transformers/
timm…），不是最小依賴。只跑測試與閘門請用 `requirements-test.txt`（CPU-only，見 §5）。

三個環境層面的既有事實，會影響你能不能用同一份檔案跑起來：

1. **沒有 venv**：原專案直接裝進全域 Python 3.12.3。這是它的選擇，不是建議；
   你要自己隔離環境請用 venv，不影響任何指令。
2. **sm_120 限制**：bf16／SDPA 可用，但沒有 FlashAttention-4、不用 DDP、不用 xformers，
   `MSDeformAttn` 也避開（YOLO26 是純 CNN，這條只在你改用 ViT 系偵測器時才相關）。
3. **磁碟與記憶體**：PNG 產出約 179 GB 等級，`yolo_train` 因此刻意 `cache=False`——
   開 RAM／磁碟快取會直接把機器壓垮。

## 2. 取得資料與資產

```bash
python scripts/fetch_data.py --guide       # 取得順序與授權提醒（不會下載任何東西）
python scripts/fetch_data.py --mkdirs      # 建立預期目錄
# 自行下載（競賽規則要求你在競賽頁先同意條款）：
kaggle competitions download -c vinbigdata-chest-xray-abnormalities-detection
```

權重不需要重訓就能拿到（B 級重現的前提）：

```bash
pip install -U huggingface_hub
hf download LawrenceBai/vinbigdata-cxr-yolo26l --local-dir . --include "runs/detect/vinbig/**"
python scripts/fetch_data.py --verify-only        # 4 支權重 + 1 支證據檔都應顯示 OK
```

## 3. Run order（A→C 的完整順序）

每一步都**冪等／可續跑**：既有輸出會被跳過，中斷後重跑同指令即可。

```bash
# 1) 標註融合（讀 15,000 張 DICOM header，~30 秒）
python -m src.data.annotations

# 2) 正規化 DICOM → PNG（18,000 張，~22 分鐘 @20 workers）
python -m src.data.preprocess --split all --workers 20

# 3) RAD-DINO 特徵快取（18,000 張 → (1369,768) fp16，~7 分鐘 @batch 96）
python -m src.data.features --split all --batch 96 --loaders 16

# 4) Stage-1 any-finding gate  ← 務必帶 --threshold recall95
python -m src.detect.stage1_classifier --threshold recall95

# 5) YOLO 標籤匯出（stratified 80/20，SEED=42）
python -m src.detect.yolo_export

# 6) 主偵測器訓練（60 epoch，imgsz 1024，batch 8）
python -m src.detect.yolo_train --model l --imgsz 1024 --epochs 60
```

訓練完後，**七支子模型**的來源是三次訓練加一個專家微調（`--rare`／`--specialist`
匯出的另兩個標籤集）：

```bash
# 稀有標註者（R11–R17）finetune：短 epoch、低 LR、FrozenBN 保留已適應 CXR 的 BN 統計
python -m src.detect.yolo_export --rare
python -m src.detect.yolo_train \
    --weights runs/detect/vinbig/yolo26l_imgsz1024-2/weights/best.pt \
    --data data/yolo_rare/data.yaml --epochs 8 --lr0 0.002 --frozen-bn --name rare_finetune

# class 0 & 2 專家（Aortic / Calcification）
python -m src.detect.yolo_export --specialist 0,2
python -m src.detect.yolo_train \
    --weights runs/detect/vinbig/yolo26l_imgsz1024-2/weights/best.pt \
    --data data/yolo_specialist/data.yaml --epochs 12 --lr0 0.002 --frozen-bn --name aortic_specialist
```

### FINAL 鏈（7-way WBF，私榜 0.274）

七條推論全部 `--conf 0.005`，異質性來自訓練子集 × 檢查點世系（best／last）× 推論視圖
（end2end 頭／NMS+TTA 頭）：

```bash
B=runs/detect/vinbig/yolo26l_imgsz1024-2/weights
R=runs/detect/vinbig/rare_finetune/weights
S=runs/detect/vinbig/aortic_specialist/weights

python -m src.detect.yolo_infer --weights $B/best.pt --conf 0.005 --out sub_base_conf0005.csv
python -m src.detect.yolo_infer --weights $B/last.pt --conf 0.005 --out sub_baselast_conf0005.csv
python -m src.detect.yolo_infer --weights $B/best.pt --augment --conf 0.005 --out sub_base_tta_conf0005.csv
python -m src.detect.yolo_infer --weights $B/last.pt --augment --conf 0.005 --out sub_baselast_tta_conf0005.csv
python -m src.detect.yolo_infer --weights $R/best.pt --conf 0.005 --out sub_rare_conf0005.csv
python -m src.detect.yolo_infer --weights $R/best.pt --augment --conf 0.005 --out sub_rare_tta_conf0005.csv
python -m src.detect.yolo_infer --weights $S/best.pt --conf 0.005 --out sub_specialist_conf0005.csv

python -m src.detect.wbf_ensemble \
    --inputs sub_base_conf0005.csv sub_baselast_conf0005.csv sub_base_tta_conf0005.csv \
             sub_baselast_tta_conf0005.csv sub_rare_conf0005.csv sub_rare_tta_conf0005.csv \
             sub_specialist_conf0005.csv \
    --out sub_wbf7_raretta_iou025.csv --iou 0.25
```

順序不影響結果（WBF 只吃同一組輸入），但**七支都要同一個 gate 模式**；只要第 4 步忘帶
`--threshold recall95`，後面七條就會全跑在 f1 gate 上，分數掉到 0.02 等級而不會報錯。

## 4. 已知陷阱（逐條都有代價）

| # | 陷阱 | 後果／正確做法 |
|---|---|---|
| 1 | `stage1_classifier` 預設是 `f1` | 裸跑會覆寫 `recall95` 的 threshold。永遠帶旗標 |
| 2 | Ultralytics AutoBatch 在 imgsz1024 + yolo26l 會 OOM 探測 | `yolo_train` 因此寫死 batch（1024→8，1280→4），別改回 `batch=-1` |
| 3 | `--frozen-bn` 加 `--imgsz 1280` | LB 0.180 vs 基線 0.205。但該實驗被 batch 8→4 的 BN 噪聲污染，**結論是「解析度本身仍是未決問題」**，不是「1280 不可用」（[`negative-results.md`](negative-results.md) §6） |
| 4 | imgsz1280 想跑就帶 `--nbs 16` | 讓梯度累積把有效批次湊回 16，穩定 BN 而不凍結它 |
| 5 | `copy_paste=0.1` 目前是 **no-op** | `yolo_export` 只寫 box 不寫 mask，ultralytics 的 CopyPaste 在 `segments` 為空時原樣回傳。等 SAM3 instance mask 產出後才會真的生效 |
| 6 | HSV 增強全設 0 | CXR 是灰度的 3 通道複製，色相／飽和度抖動是純噪 |
| 7 | `--augment` 與 end2end 頭互斥 | `yolo_infer` 會自動切成 NMS 頭；手動指定 `--end2end` 加 `--augment` 是矛盾請求 |
| 8 | 座標必須是原圖像素 | 投影到 canvas 會把 LB 打成 0.06（[`INFER.md`](INFER.md) §1） |
| 9 | 用公榜選模型 | 本專案差點死在這條上（[`negative-results.md`](negative-results.md) §1）；請用 `python -m src.eval.val_drift` 看 val mAP@0.4 ≈ 0.1993 |
| 10 | 改 `SEED` | `config.SEED=0`（探針／訓練）與 `yolo_export.SEED=42`（切分）是**刻意不同**的；動 42 會重新切分，所有下游 LB 數字失效。由 `tests/test_contract_constants.py` 釘住 |
| 11 | 把 `WBF_IOU_THR=0.55` 當成提交檔融合的閾值 | 0.55 用在**標註端**（多醫師 GT 融合）；提交檔端 FINAL 用 `--iou 0.25`。兩件事，別混用 |

## 5. 測試與 CI 的邊界

```bash
python -m pip install -r requirements-test.txt     # CPU only，不含 torch
python -m compileall -q src tests tools infer_one.py
python -m pytest                                   # 105 passed／11 skipped
python tools/repo_hygiene.py && python tools/zh_variant_scan.py && python tools/path_depth_audit.py
```

`.github/workflows/ci.yml` 有兩個 job。`contracts`（Ubuntu）跑的就是上面四行、同一個順序；
`windows`（Windows）在同一份 CPU 清單上把 `pytest` 再跑一次。第二個 job 不是裝飾：這些測試
既讀原始碼也讀檔案位元組，只有在真正的 Windows 檔案系統與行尾行為下走一遍，才敢說這份測試不含
POSIX 假設。

CI 上的 11 個 skip 與 GPU 無關——10 個是本地 RAD-DINO 特徵快取缺席
（`test_features_dataset.py`，那些 `.npy` 是競賽影像的衍生物，不進倉也無法憑空生成）、
1 個是 `test_yolo_train_frozenbn.py` 要碰真實的 `torch.nn.Module`，逐條拆解見
[`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md) §2。YOLO 匯出的兩支測試不屬於這一類：
`test_yolo_export.py` 與 `test_yolo_export_rare.py` 在 tmp 目錄合成假 PNG 與假標籤表，把
`src.config` 的 `PNG_DIR`／`META_DIR`／`OUT`／`TRAIN_CSV` 指過去後實跑一次匯出，所以本節
開頭那條 `python -m pytest` 在還沒下載任何授權資料的機器上就會實跑，而不是整檔 skip。
`@pytest.mark.gpu` 在 `pyproject.toml`
註冊、由 `tests/conftest.py` 實作，但目前沒有任何測試使用它：需要權重與顯卡的驗證留在本檔
的指令裡，由人在有卡的機器上執行。

六支契約測試各擋一種漂移：`test_metric_contract.py` 綁提交檔的 6 欄格式與座標尺度；
`test_contract_constants.py` 綁 `docs/architecture.md` §5 那張常數表；
`test_inference_contract.py` 綁推論鏈（`src.detect` 不含 torch 也能匯入、佔位列只有一處定義、
gate 快取的指紋失效）；`test_docs_match_code.py` 綁文件聲明與倉庫實體逐字對照（用 AST 讀
原始碼，不執行 torch）；`test_publication_gate.py` 綁檔案系統事實（無 DICOM／PNG／權重、
證據檔大小與 SHA256、CPU 與 GPU 依賴清單切分）；`test_repo_gates.py` 直接 import `tools/` 那三支
閘門，讓違規條目出現在 pytest 的輸出裡，而不是只留在工具的 stdout。

**CI 綠燈不等於分數可重現。**這是本倉最容易被誤讀的一點：測試證明格式契約與常數沒漂移，
不證明 mAP 數字。分數的可溯源分層（A＝Kaggle 實評／B＝隨附檔案可算／C＝需本地快取重建）
寫在 [`results.md`](results.md) §2；想知道你的重跑跟原本的 0.274 差多少，唯一客觀依據是
把你的提交檔上傳 Kaggle，或用 `val_drift` 在獨立驗證集上對照 val 分數。

## 6. 無法重現的部分（誠實列出）

1. **Test GT 不公開**：Kaggle 私榜的 3,000 張沒有 ground truth，本倉無法在本地算出任何
   test mAP。所有 test 端數字只能來自 Kaggle 評分記錄。
2. **205.96 GB 的原始資料不在倉內**：授權禁止散布（[`dataset-sources.md`](dataset-sources.md) §4）。
3. **train 端 wall-clock 未記錄**在隨附資產中，所以本文件不給訓練時間估計；
   資料前處理與特徵擷取 的分鐘數是原始 README 留存的實測值。
4. **隨機性殘留**：seed 固定，但 bf16／cuDNN autotune／多工程式的非確定性仍可能造成
   小幅漂移；同一份指令重跑不保證逐 epoch 曲線完全相同。
5. 已證偽且不隨附的實驗產出（`raddino_fuse`、`imgsz1280_b1`、`seed123` 權重）無法照本文件
   取回——那是刻意決定，理由見 [`negative-results.md`](negative-results.md) §3。
