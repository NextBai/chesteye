# 授權與歸屬

## 1. 本倉程式碼

| 項目 | 值 |
|------|-----|
| 授權 | GNU Affero General Public License v3.0 |
| 全文 | [`../LICENSE`](../LICENSE)（AGPL-3.0 本文，未加附加條款） |
| 涵蓋範圍 | `src/`、`scripts/`、`tests/`、`tools/`、`infer_one.py`、README 與 `docs/` |

之所以是 **AGPL** 而不是寬鬆授權，有兩條獨立理由同時成立：

1. **上游傳染性**：本倉的偵測器建立在 `ultralytics` YOLO26 之上（見 §2），
   該套件採 AGPL-3.0，本倉程式碼是其衍生作品。
2. **競賽規則要求**：VinBigData 競賽的 Public Code Sharing 條款要求公開分享的
   衍生程式碼以 **OSI 認可的授權**釋出；AGPL-3.0 屬 OSI 認可條款，因此同時合規。

選 AGPL 的實際代價你要知道：AGPL 第 13 條規定，若你把本倉程式碼（或其衍生品）
**透過網路服務提供給他人**，必須讓該服務的使用者能取得對應的完整原始碼。
自行研究、離線使用、或把成果寫進論文都**不**觸發這條；架一個公開的 CXR 推理
網頁則會。若你的用途與這條衝突，請先與本倉授權維持一致或另行取得上游許可，
本倉不額外授予寬鬆條款。

## 2. 上游模型與套件（2026-12-01 查核授權原文）

下表每一列的授權欄都是**實際開頁讀到的原文**，不是網頁轉述或憑記憶推斷；
查核來源與限制一併寫進 `data/MANIFEST.json` 的 `license_source` 欄。

| 上游 | 用途 | 授權（查核方式） |
|------|------|------------------|
| `ultralytics` YOLO26（lock 於 8.4.83） | 唯一產生 box 的偵測器架構 | AGPL-3.0．GitHub `LICENSE` 首行「GNU AFFERO GENERAL PUBLIC LICENSE / Version 3」＋ PyPI 條目 `license=AGPL-3.0`、classifiers 為 AGPLv3+ |
| `microsoft/rad-dino` | 凍結特徵來源（Stage-1 gate 與 14 類 re-rank），從不產生 box | MIT．模型卡原始 README 同時出現 `license_name: mit` 與「**License:** MIT」（該連結指向模型卡自己的 `LICENSE` 檔，非本倉）兩處宣告（`github.com/microsoft/RAD-DINO` 的 LICENSE 原始檔傳回 404，故授權以模型卡為準） |
| `facebookresearch/dinov2` | RAD-DINO 的起始權重（模型卡記載 Finetuned from `dinov2-base`） | Apache-2.0．上游 `LICENSE` 原文首兩行「Apache License / Version 2.0, January 2004」 |
| `facebook/sam3` | 延後路徑（C1 mask→tight-bbox 精修 spike），**未進入 FINAL 鏈** | 自訂條款（Hugging Face 上的 non-OSI 條款）、**gated**，需自行同意條款才能下載。本倉只做數值驗證與探針，不在執行期 import SAM3 |

其餘以 pip 形式使用的相依（`torch==2.11.0+cu128`、`transformers`、`timm`、
`pydicom`、`opencv-python`、`pandas`、`scikit-learn`、`ensemble-boxes` 等，
完整清單見 `requirements.txt`），本倉**未逐一重新驗證**各發布套件內的授權檔，
取用時請依該套件發布版本自行確認。其中 `ensemble-boxes`（WBF 的實作來源）是本倉
成果鏈的核心依賴，值得特別點名。

## 3. 資料授權：為什麼倉庫裡一張影像都沒有

| 項目 | 記錄值（`data/MANIFEST.json`） |
|------|-------------------------------|
| 名稱 | VinBigData Chest X-ray Abnormalities Detection |
| 來源 | Kaggle competition `vinbigdata-chest-xray-abnormalities-detection` |
| 授權 | Kaggle Competition Rules（屬競賽條款，**非** OSI 軟體授權） |
| 組成 | 18,000 張 DICOM（train 15,000／test 3,000）， competition 頁標示 205.96 GB |
| 標註 | `train.csv` 每個 object 一列，資深放射科醫師經 VinLab 標註；多標註者 |
| 來歷 | 越南醫療機構的去識別化胸部 X 光；建置流程見 VinDr-CXR 論文的資料描述 |
| 再散布 | **禁止**（原文見下） |

競賽規則原文：

> You agree not to transmit, duplicate, publish, redistribute or otherwise
> provide or make available the Competition Data to any party not
> participating in the Competition.

因此本倉的不含任何影像或其衍生物的硬性處置：18,000 張 DICOM、由其轉出的
PNG、RAD-DINO feature cache（`data/` 全目錄）一律不進 git、不上 Hugging Face。
`scripts/fetch_data.py` 只印取得指令與做本機驗證，**不代跑下載**，也不產生任何
資料檔。倉庫內唯一隨附的資料型產出是 `docs/evidence/sub_wbf7_raretta_iou025.csv`
（1,480,716 bytes，3,000 列），內容只有類別、信心與框座標，不含影像也不含病人識別資訊。

精確一點說明「授權有幾層」：資料創建者對外界另有其釋出條款，但**對參賽者而言
拘束力較強的是競賽規則**，本倉照規則行事；`MANIFEST.json` 的 `license` 欄因此記
「Kaggle Competition Rules」而非某個 CC 條款。若你要把影像用在本倉之外，請直接
向資料來源與 Kaggle 規則確認你的用途是否被允許，不要以本倉的文件作為依據。

## 4. 本專案訓練的權重

四支 YOLO26l 檢查點合計 212,278,852 bytes，放在 Hugging Face
`LawrenceBai/vinbigdata-cxr-yolo26l`（連結、位元組數與 SHA256 見
[`../models/README.md`](../models/README.md)）。它們是訓練產出、不是原始資料，
因此不受 §3 的影像散布限制約束；但請理解這是一項**有判斷成分的決定**：
權重是在競賽標註上訓練得到的衍生成果，是否構成資料集的衍生著作各司法區見解不同，
本倉不給法律意見。保守且充分的做法是沿用權重時一併標註訓練資料來源（§3 的引用格式），
並保留本倉的 AGPL-3.0 聲明。

已證偽實驗的權重（`raddino_fuse`、`imgsz1280_b1`、`seed123`）**不發布**，
理由是避免誤用，細節見 [`negative-results.md`](negative-results.md) §3。

## 5. 歸屬與貢獻說明

- 本專案為**單一研究者的獨立研究**：資料管線、訓練、推論、評估與本文件均由同一人完成，
  沒有團隊分工，因此不存在需要說明的貢獻者順序問題。
- 文件與檢查腳本是在 AI 輔助下整理與校對的；**效能數字不是**——本倉所有分數都來自
  Kaggle 實際評分或倉庫內檔案的可計算值，口徑與出處逐條列在
  [`results.md`](results.md) §2 的可信度分層表。
- 文中提到其他參賽者時一律以名次稱呼（例如「第一名 0.314」），不列個人帳號、姓名或
  任何可識別資訊；指導教授與機構若有參與，亦以角色稱呼表示。
- 提及的模型、機構與競賽名稱僅用於指明來源與對應關係，不構成任何一方的背書；
  本倉與 VinUniversity、Kaggle 或上游模型發布者之間沒有贊助或合作關係。

## 6. 免責

本倉依 AGPL-3.0 「AS IS」提供，不含任何明示或默示擔保。醫學相關部分特別聲明：

1. **這不是醫療器材，也不得作為臨床診斷依據。** 這是競賽研究，模型未經臨床驗證，
   輸出可能漏診或誤診，任何真實病例判斷都必須由合格醫療專業人員負責。
2. 所有數字為**特定硬體與特定切分**上的實測值（單張 RTX 5090、seed 42 的 80/20 切分）。
   換資料、換 GPU 世代或換隨機種子都可能明顯不同。
3. **CI 綠燈不等於分數可重現。** 本倉的測試只覆蓋不需 GPU 的純邏輯層
   （見 [`reproduction.md`](reproduction.md) §測試與 CI 的邊界）；重跑訓練指令不會
   精確復原私榜 0.274，因為 Kaggle test split 的 GT 不公開。
4. 公榜（public LB）**不可**用來選模型。本倉曾經差點把「公榜 0.247／私榜 0.207」當成
   成果發布，該錯誤的完整數字見 [`negative-results.md`](negative-results.md) §1。

## 7. 建議引用方式

若你在研究或報告中引用本實作，建議包含四件事：

1. 倉庫名稱與 URL，加上你引用的 commit（`git rev-parse HEAD`）。
2. 使用的 checkpoint 檔名與 SHA256（見 `models/README.md`）。
3. 資料來源聲明：VinBigData Chest X-ray Abnormalities Detection（Kaggle 競賽，
   引用格式與授權見 `data/MANIFEST.json` 的 `citation`／`redistribution` 欄）。
4. **指標口徑**：PASCAL VOC 2010 all-points mAP@IoU>0.4、class 0–13、
   3,000 張 test，並註明是私榜（private）而非公榜。口徑定義寫在
   [`results.md`](results.md) §1——這個競賽的公／私榜差距可以大到 0.040，
   不寫口徑的 mAP 數字在本專案幾乎沒有可比性。
