# Interim Report 資料包：由開始到而家做過嘅嘢、程式點用、點運作

整理日期：2026-12-21；**最後更新：2026-12-24 傍晚**（加入 Plan B 三 seed 蒸餾結果、Plan A `ca-a`、Plan C 同 D 嘅 Phase 3 結果，見 5.6–5.10）。資料來源：repo 嘅 git 紀錄（`main`、`phase2/quick-wins`、`claude/practical-wozniak-8j1qo6`）、PR #1–#6、`plans/`、`results/*.csv`、`localSetup.md`、`cmd.md`。
**準確度數字由 `results/*.csv` 抄出嚟，冇改過**（例外：5.7 嘅 crab AP 抄自 `runs/logs/`；5.5 嘅 FPS 係 `common/benchmark.py` 嘅量度，未有存入 CSV；5.6 第二輪蒸餾抄自 Colab notebook 嘅輸出，結果行仲喺 Google Drive，未併入 repo 嘅 CSV）。除咗 Plan C 嘅 input size 同 Plan B 第二輪蒸餾有 3 個 seed，其餘全部係 **seed 0 一個 seed 嘅探索數字**，唔可以當結論（見第 6 節 claim rule）。

交 interim report：**2027-01-16（六）**；interim demo：**2027-02-05 前**（同 supervisor 同 second examiner 約）。

---

## 1. 呢個程式做緊乜

FYP 題目：**Robust object detection under challenging visual conditions**（喺困難視覺環境下嘅穩健物件偵測）。四個組員各自負責一個子題目，全部放喺同一個 repo，最後合成一個 demo app：

| Plan | 子題目 | 數據集 | 模型 | 想證明乜 |
|---|---|---|---|---|
| A | 水底偵測（`underwater/`） | Brackish（CC BY 4.0） | YOLO26n + attention / 影像增強 | Attention（同增強）提升水底偵測，同時保持 ≥ 30 FPS |
| B | 惡劣天氣 + 知識蒸餾 WeatherDistill（`weather/`） | DAWN（霧、雨、雪、沙塵） | YOLO26m teacher → YOLO26n student | 蒸餾令細模型追返部分大模型嘅準確度 |
| C | 細物件（`smallobject/`，負責人 Ku Sui Ki） | VisDrone（無人機） | YOLO26n + P2 head、attention、NWD loss | 多尺度融合、attention 同 NWD 提升細物件偵測（AP_small） |
| D | 偽裝物件分割 CamoEdge（`camoedge/`） | COD10K + CAMO | PVTv2-B2 encoder-decoder + 邊緣分支（純 PyTorch） | 邊緣引導改善偽裝物件分割，尤其係邊界 |

A、B、C 係 **detection**（Ultralytics YOLO26，pin 死 `8.4.175`）；D 係 **segmentation**（純 PyTorch，唔用 Ultralytics，決定 D4）。

---

## 2. 時間線：由開始到而家做過嘅嘢

| 日期 | 做咗乜 | 喺邊 |
|---|---|---|
| 2026-10 初 | 開 repo；加 YOLO Colab notebook template、webcam demo、Visual Studio project；寫 governance、workflow、policies | `3dc0136f` → `986de2a9` |
| 2026-10-11 | **Scaffolding（PR #1）**：四個 plan 嘅全部代碼初稿（訓練、resume、評估、記錄結果、demo tab）、共用代碼 `common/`、計劃書 `plans/`、四本 Colab notebook、Gradio demo app、測試 | PR #1 |
| 2026-10-17 | 修正 manifest、**DAWN class 編號錯咗**（原本跟 COCO 由 1 數，會訓練錯 class）→ 按名重新編號（D11）；下載 DAWN 同 Brackish 並檢查 label | `4e19c291`、D11 |
| 2026-10-17 | **發現 Brackish 嘅 Roboflow split 漏 frame**：89 段片全部同時出現喺 train/val/test（perceptual hash 連到 14,446/14,674 張）→ 改為**按片段重新分 split**（11,612 / 1,575 / 1,487），split list 放 `common/splits/brackish/`（D13）；Brackish 因為 CC BY 4.0 可以 commit 入 repo | `1eced554` → `3dd7cd36`、D13 |
| 2026-10-17 | 第一次真訓練：Plan A baseline 1 epoch（mAP50 0.470，只係 pipeline check） | `results/underwater.csv` |
| 2026-10-17/18 | Plan A baseline 20 epoch（RTX 4060 Laptop，2 小時）：mAP50 0.584；**發現 crab 完全偵測唔到**；epoch 7 之後 overfit。加結果圖 `common/plotResults.py`、`cmd.md` | PR #2 |
| 2026-10-22 | 一個雲端 CPU container 嘅嘗試（PR #3）**關閉冇 merge**；之後規定**全部喺自己部 PC 跑**（RTX 5060 Ti 16 GB） | PR #3（closed） |
| 2026-10-22 | **本地 GPU 設定（PR #4）**：Python 3.12 `.venv`、PyTorch 2.11.0+cu128；準備齊四個數據集（VisDrone、COD10K + CAMO 第一次）；87 個 fast test 通過；四個 plan 各跑 1 epoch 全部成功；寫 `scripts/trainAllPlans.py`（一次過順序訓練四個 plan）同 Windows scheduled task；修咗 8 個問題（見 `localSetup.md`，例如結果 CSV 誤判「已記錄」、`-dirty` commit 標記、Plan D 冇輸出權重） | PR #4、`localSetup.md` |
| 2026-10-22 21:59 → 10-23 01:38 | **Phase 1：四個 plan 嘅 50 epoch baseline**（seed 0，共約 3 小時 40 分鐘） | `8b527eca`、`4b715b1a` |
| 2026-10-27 → 11-19 | **Proposal 初稿**（英文，ch 1–3 約 2,950 字，26 個 APA reference 上網核對過）；cover page、組員名、分工仲未填 | PR #5（draft），`proposal/proposal.md` |
| 2026-12-11 | **中期時間表** `plans/06-middle-stage-schedule.md`（跟 Topic 7 日期）；**D14：crab AP 0 係泛化失敗，唔係 bug** | `1862b0c2` |
| 2026-12-11 | **Phase 2 quick wins**：加 `trainAllPlans --phase 2`，跑晒四個 plan 嘅 quick win（seed 0, 50 epoch） | `ae874bc2`、`1ccd4f24`，PR #6 |
| 2026-12-20 | D9：repo 保持公開（LICENSE 係 AGPL-3.0，同 Ultralytics 一致） | `28ad8322` |
| 2026-12-20 | **Plan C input size 補齊 seed 1、2**：960 px 對 640 px 嘅提升過到 claim rule | `f25f7e75` |
| 2026-12-21 | Plan B 加 `--teacher-scale`，可以用更大嘅 YOLO26l teacher；準備 Colab 試跑，Google Drive 只用 `FYP` folder | `3f622312`、`a8b63a07` |
| 2026-12-23 | **第一次量 FPS**：Plan A、B、C 七個模型全部過 30 FPS（5.5） | `common/benchmark.py` |
| 2026-12-23 | 分工改為 **Plan B 喺 Google Colab（L4），A、C、D 喺本機**；YOLO26l teacher 喺 Colab 訓練完（5.6） | `results/weather.csv` |
| 2026-12-23 | 蒸餾模式都可以揀較大 teacher；喺 Colab 跑完對照組同兩種蒸餾，**兩種都差過對照組**（5.6） | `519d20f9` |
| 2026-12-23 | 工作 repo 由 X: 搬去 I:（`I:\yolo-fyp`），X: 留作舊副本 | — |
| 2026-12-23 | **Phase 3 開始**：`eca-a`、`simam-a` 完成，`ca-a` 跑到 19/50 epoch 暫停（5.7） | `results/underwater.csv` |
| 2026-12-24 | Phase 3 繼續：`ca-a`、D `E3`、C `dysample`、`wfusion`、`cbam`、`eca` 完成（5.7–5.9） | `results/*.csv` |
| 2026-12-24 | **Plan B 第二輪蒸餾（Colab，fold 0，3 seed）：只蒸餾類別過到預定標準，+3.0 點 mAP50-95**（5.6）；整好 fold 1–4 嘅 notebook | Google Drive |

### Pull request 一覽

| PR | 內容 | 狀態 |
|---|---|---|
| [#1](https://github.com/keithku321/object-detection/pull/1) | Multi-task scaffolding、Ultralytics、demos | Merged |
| [#2](https://github.com/keithku321/object-detection/pull/2) | Plan A baseline 20 epoch 結果、圖、筆記 | Merged |
| [#3](https://github.com/keithku321/object-detection/pull/3) | 雲端 container 試跑四個 plan | Closed（改用本地） |
| [#4](https://github.com/keithku321/object-detection/pull/4) | 本地 GPU 設定、1 epoch 檢查、50 epoch Phase 1 baseline、最終權重規則 | Merged |
| [#5](https://github.com/keithku321/object-detection/pull/5) | Proposal 大綱同英文初稿 | Draft |
| [#6](https://github.com/keithku321/object-detection/pull/6) | Phase 2 quick wins：中期時間表、D14、初步結果、Plan C 三 seed | Open |

---

## 3. 點樣運作（系統設計，Ch 3B / 3C 用）

### 3.1 整體架構

```
datasets/manifest.json ──► 每個 plan 嘅 prepare 腳本（下載、SHA-256 檢查、轉格式、分 split/fold）
                                     │
                                     ▼
scripts/trainAllPlans.py ──► underwater.train / weather.train / smallobject.train / camoedge.train
   （逐個 plan 開獨立 process，                    │
     即時顯示輸出 + 寫 log，PC 唔准瞓）            ▼
                          common/training.py（A、B、C 共用：train → resume → evaluate → log）
                                     │
              ┌──────────────────────┼──────────────────────────┐
              ▼                      ▼                          ▼
   results/<task>.csv       results/plots/<task>/*.png     runs/weights/*.pt
   （每次 run 一行：指標、      （loss 曲線、mAP、per-class、   （A、D 最終權重可以
     GPU、git commit、版本）      per-weather、confusion matrix） commit；B、C 唔得，D8）
                                     │
                                     ▼
                     demo/app.py（Gradio，四個 tab，每個 plan 一個 demoTab.py）
                     demo/webcam.py（即時 webcam）
```

### 3.2 模組表

| 範圍 | 檔案 | 作用 |
|---|---|---|
| 共用 | `common/datasets.py` | 按 manifest 下載、checksum、解壓（Mendeley 要自己嘅 User-Agent 先唔會 403） |
| 共用 | `common/training.py` | A、B、C 共用嘅訓練迴圈；所有 train/val/predict 都傳 `nms=False`，即係用 YOLO26 嘅 NMS-free one-to-one head 量準確度，同量速度一致 |
| 共用 | `common/modules.py`、`registerModules.py` | 自訂層（Coordinate Attention、ECA、SimAM、DySample、weighted fusion）；登記 CBAM（Ultralytics 有但 YAML 用唔到）；插層後用 layer map 載入 pretrained 權重 |
| 共用 | `common/results.py`、`summariseResults.py` | 寫結果行；多 seed 計 mean ± std |
| 共用 | `common/benchmark.py` | 速度量度：batch 1、FP16、640 px、50 次 warm-up、300 次計時 |
| 共用 | `common/plotResults.py` | 每次 run 自動出 PNG 結果圖 |
| A | `underwater/prepareBrackish.py`、`enhance.py`、`degrade.py`、`train.py` | 按片段重分 split；grey-world 白平衡 + CLAHE 增強（U1）；人工混濁測試（U5）；variant 例如 `baseline`、`cbam-a`、`eca-a` |
| B | `weather/prepareDawn.py`、`distillTrainer.py`、`evalByWeather.py`、`prune.py`、`quantise.py` | DAWN 5-fold；喺 Ultralytics 內置蒸餾上面加 class + box 蒸餾項；按天氣分開評估；剪枝（未完成）同 INT8 |
| C | `smallobject/train.py`、`evalCoco.py`、`nwdLoss.py` | variant 用 `+` 連（例如 `p2+eca+nwd`）；COCO AP_small（maxDets 提到 500）；NWD box loss |
| D | `camoedge/model.py`、`losses.py`、`metrics.py`、`train.py`、`evaluate.py` | 一個網絡 class 出 E1–E6；structure loss、edge loss；S-measure、E-measure、weighted F、MAE、boundary F |
| Demo | `demo/app.py`、`demo/webcam.py` | 四個 tab，可以揀 baseline 或 proposed 模型 |
| 測試 | `tests/`（12 個檔） | fast test 預設跑；`slow` test 用 `coco8` 真係訓練 1 epoch |

**冇用 database**：所有結果用 CSV（`results/<task>.csv`），數據集用 `datasets/manifest.json` 描述。

### 3.3 結果 CSV 欄位（schema）

- Detection（A、B、C）：`task, model, variant, seed, map50, map50_95, precision, recall, parameters, gflops, gpu, commit, ultralytics, torch, timestamp, notes`（C 再加 `apCoco, ap50Coco, ap75Coco, apSmall, apMedium, apLarge`；B 每個天氣再有一行 `variant@fog` 等）
- Segmentation（D）：`task, model, variant, seed, sAlpha, eMean, eMax, fWeighted, mae, boundaryF, images, parameters, gpu, commit, ...`
- `notes` 記低 split、head（`one2one(nms=False)`）、epochs、imgsz 等。

### 3.4 實作上遇到嘅問題（Ch 3C Implementation issues 直接用得）

| 問題 | 點處理 |
|---|---|
| Brackish 原本 split 漏 frame（同一段片喺 train 同 val 都有） | 按片段重分（D13）；準確度低咗但係誠實 |
| DAWN YOLO 檔 class 編號跟 COCO 由 1 數 | 按 class 名重新編號，用 1,027 張圖嘅 VOC 名核對（D11） |
| YOLO26 validation 預設**唔係** NMS-free | 全部傳 `nms=False`，每行結果寫明用咩 head |
| CBAM 喺 Ultralytics 有但 YAML 用唔到、channel 唔跟 width 縮放 | `registerModules.py` 登記並填真 channel 數 |
| 插自訂層後 pretrained 權重對唔上 | lazy channel inference + 明確 layer map；檢查 "Transferred N/M items" |
| Ultralytics 內置知識蒸餾（`distill_model=`） | Plan B 只需 subclass 加 class + box 項，代碼少咗好多 |
| AP_small 預設每張圖最多 100 個偵測 | `evalCoco.py` 提到 500（VisDrone 一張圖物件好多） |
| 結果行配對唔睇 epoch 數，重跑會唔記錄 | 暫時用 `--label`（例如 `baseline-50ep`）同 `FYP_RESULTS_FOLDER`；根本修正留俾團隊決定 |
| Windows：`python` 係 3.11、`py` 係 3.15；長訓練會瞓機；console code page | 用 `py -3.12 -m venv`；runner 叫 Windows 唔好瞓；強制 UTF-8 |
| Repo 喺 HDD，讀圖慢 | 記低喺 `localSetup.md`，有需要搬去 NVMe |

### 3.5 技術棧

Python 3.12、PyTorch 2.11.0+cu128、Ultralytics 8.4.175（pin 死，D5）、PySODMetrics 1.6.2、Gradio、Matplotlib、pytest。硬件：Intel i7-14700KF、32 GB RAM、**RTX 5060 Ti 16 GB**、Windows 11（早期 20 epoch 用 RTX 4060 Laptop）。Plan A、C、D 全部喺本地 GPU 跑；Plan B 由 2026-12-23 起喺 Google Colab（NVIDIA L4）跑，用另外寫嘅 notebook（repo 入面四本 plan notebook 未喺 Colab 跑過）。速度數字只喺本地 RTX 5060 Ti 量。

---

## 4. 結果：Phase 1 baseline（50 epoch，seed 0，2026-10-22/23，commit `8b527eca`）

| Plan | Run | 主要指標 | 其他 |
|---|---|---|---|
| A | `baseline-50ep`（YOLO26n） | val mAP50 **0.597**，mAP50-95 0.344 | crab 0.000；最好 epoch 係第 6 個（overfit）；2.39 M 參數、5.38 GFLOPs |
| B | `teacher`（YOLO26m） | fold 0 mAP50 **0.647**，mAP50-95 0.382 | 20.4 M 參數、68.1 GFLOPs |
| B | `student`（YOLO26n） | fold 0 mAP50 **0.635**，mAP50-95 0.405 | teacher 只高 1.2 點 → 蒸餾空間細 |
| C | `baseline`（YOLO26n，640 px） | val mAP50 **0.291**，AP_small 0.083 | 5.39 GFLOPs |
| D | `E1`（PVTv2-B2） | S-measure **0.853** COD10K / **0.854** CAMO | 25.1 M 參數，352 px |

Plan B 按天氣（mAP50，teacher 對 student）：霧 0.654 / 0.585（+6.9）、雨 0.706 / 0.636（+7.0）、雪 0.866 / 0.835（+3.1）、**沙塵 0.630 / 0.732（−10.2）**。

---

## 5. Phase 2 quick wins（重點）

### 5.1 Phase 2 係咩

主計劃（`plans/00-main-plan.md` §7）將工作分 Phase 0–7。**Phase 2 = quick wins：只改 config 或 loss，唔加新模組**，目的係快啲搵到第一個改進，同埋喺做大改動（Phase 3 新模組）之前檢查 pipeline。

| Plan | 計劃要做（ID） | 實際跑咗嘅 run | 點改 |
|---|---|---|---|
| A | U2 CBAM；U1 增強 | `cbam-a`；`enhance-baseline` | 喺位置 (a) 插 Ultralytics 內置 CBAM；train 同 val 圖先做 grey-world 白平衡 + CLAHE，再訓練普通 baseline |
| B | Teacher 再訓練；W2 蒸餾 trainer 檢查（λ = 0） | `teacher-100ep`、`student-100ep`、`distill-lambda0` | teacher/student 訓練長一倍（100 epoch）；載入 Phase 1 teacher 但蒸餾權重 = 0，應該等於普通 student |
| C | S1 P2 head；input size 比較 | `p2`；`baseline@960` | 加 stride-4 偵測層；input 由 640 提到 960 px（batch 8） |
| D | E2 structure loss | `E2` | BCE 改做 weighted BCE + weighted IoU |

一條指令跑晒（約一晚）：

```powershell
.venv\Scripts\python.exe -m scripts.trainAllPlans --phase 2 --epochs 50 --project runs
```

### 5.2 結果（seed 0，50 epoch，commit `ae874bc2`，2026-12-11）

| Plan | Run | 主要指標 | Phase 1 參考 | 解讀 |
|---|---|---|---|---|
| A | `cbam-a`（U2） | val mAP50 0.601，mAP50-95 0.353（crab 0.000） | 0.597 / 0.344 | +0.4，喺一個 seed 嘅誤差之內；參數 2.39 → 2.49 M |
| A | `enhance-baseline`（U1） | val mAP50 0.592，mAP50-95 0.339（crab 0.000） | 0.597 / 0.344 | −0.5；增強**救唔返** crab（D14 成立） |
| B | `teacher-100ep` | fold 0 mAP50 0.638 | `teacher` 50 ep 0.647 | 訓練多一倍冇幫助：YOLO26m teacher 已經飽和 |
| B | `student-100ep` | 0.630 | `student` 50 ep 0.635 | 一樣 |
| B | `distill-lambda0` | 0.628 | `student` 0.635 | 控制組表現同普通 student 差唔多，**蒸餾 trainer 檢查通過** |
| C | `p2`（S1） | val mAP50 0.267，AP_small 0.078 | 0.291 / 0.083 | −2.4；新 head 冇 pretrained 權重（只有 layer 0–16），50 epoch 可能唔夠 |
| C | `baseline@960` | val mAP50 0.390，**AP_small 0.138** | 0.291 / 0.083 | **+9.9 mAP50，AP_small 相對 +66 %**；GFLOPs 5.4 → 12.5 |
| D | `E2` | S-measure 0.851 COD10K / 0.852 CAMO | E1 0.853 / 0.854 | S 持平；E-mean +2.7 / +1.9，weighted F +2.3 / +1.5，MAE 略低 |

Plan D E1 → E2 詳細（COD10K / CAMO）：

| 指標 | E1 | E2 |
|---|---|---|
| S-measure ↑ | 0.853 / 0.854 | 0.851 / 0.852 |
| E-mean ↑ | 0.882 / 0.889 | 0.908 / 0.907 |
| Weighted F ↑ | 0.717 / 0.780 | 0.740 / 0.795 |
| MAE ↓ | 0.0288 / 0.0554 | 0.0286 / 0.0542 |
| Boundary F ↑ | 0.390 / 0.417 | 0.396 / 0.421 |

### 5.3 Plan C input size，三個 seed（2026-12-20，commit `28ad8322`）

唯一一個已經有 3 seed 嘅比較（seed 0、1、2，50 epoch，`val`，NMS-free head）：

| 指標 | 640 px | 960 px | 提升 |
|---|---|---|---|
| mAP50 | 0.295 ± 0.003 | 0.393 ± 0.004 | +9.8 |
| mAP50-95 | 0.161 ± 0.002 | 0.229 ± 0.002 | +6.8 |
| AP_small | 0.084 ± 0.002 | 0.138 ± 0.001 | +5.4 |

**過到 claim rule**（> 1 點兼 > std）。GFLOPs 多一倍以上，但喺 RTX 5060 Ti 上約 140 FPS，過到 ≥ 30 FPS（5.5）。

### 5.4 Phase 2 帶出嚟嘅結論（Phase 3 點行）

- **A：** 兩個 quick win 都救唔到 crab，支持 D14（模型記住咗訓練片入面靜止 crab 嘅位置）。報告用其餘 5 個 class 比較，crab 獨立報告，唔好收埋。
- **B：** teacher 只高 student 約 1 點，蒸餾好難見到明顯提升。當時嘅選擇：用更大 teacher（YOLO26l/x），或者只喺 teacher 領先嘅天氣（霧、雨、雪）報告蒸餾效果。**之後揀咗用 YOLO26l，結果見 5.6。**
- **C：** input size 係最大槓桿。公平比較要統一 image size，團隊要決定所有 Plan C run 係咪轉 960 px（訓練成本加倍；FPS 已量，唔係障礙）。
- **D：** 用 E2 做 E3（邊緣分支）嘅基礎；E2 嘅提升喺 E-measure 同 weighted F，唔喺 S-measure。

### 5.5 速度（2026-12-23，RTX 5060 Ti，三次平均）

量法：batch 1、FP16、end-to-end head（冇 NMS）、50 次 warm-up、300 次計時。

| Plan | 模型 | 輸入 | 協議 FPS | 真圖完整 predict FPS |
|---|---|---|---|---|
| A | `baseline-50ep` | 640 | 146 | 100 |
| A | `cbam-a` | 640 | 136 | 88 |
| B | `student`（YOLO26n） | 640 | 147 | 109 |
| B | `teacher`（YOLO26m） | 640 | 133 | 110 |
| C | `baseline` | 640 | 140 | 111 |
| C | `baseline@960` | **960** | 140 | 96 |
| C | `p2` | 640 | 115 | 97 |

- **七個模型全部過到 ≥ 30 FPS。** 960 px 唔係協議標準嘅 640 px，報告要註明。
- 真圖 FPS 包前處理同後處理，唔包讀檔；每個模型只用一張圖重複量，只作參考。
- **唔好寫「960 px 冇速度代價」：** YOLO26m 嘅 GFLOPs 係 YOLO26n 約 12.6 倍，但 FPS 只差約 10 %，好可能係 PyTorch／CPU 開銷限制咗速度（推論，未證實）。喺細裝置上差距可能大好多。
- 量度時開住其他程式（GPU 約 10 % 使用率），最終報告要喺乾淨環境重跑。
- **未量：** Plan D（`benchmark.py` 只識載入 YOLO 權重）、YOLO26l teacher、Phase 3 模型。

### 5.6 Plan B：換大 teacher 同蒸餾（2026-12-23/24，Colab NVIDIA L4）

**第一輪（2026-12-23）。** 全部係 fold 0、seed 0、50 epoch、`last.pt`。`student-colab` 係喺同一部 Colab 訓練嘅普通 student，即係對照組。

| Run | 係乜 | mAP50 | mAP50-95 | 同對照組比（mAP50-95） |
|---|---|---|---|---|
| `teacher-l` | YOLO26l teacher（24.8 M 參數、86.5 GFLOPs） | 0.719 | 0.424 | +6.4 |
| **`student-colab`** | **對照組：YOLO26n，冇蒸餾** | **0.580** | **0.360** | — |
| `distill-feat-teacher-l` | 只蒸餾特徵（λ = 6） | 0.535 | 0.327 | **−3.3** |
| `distill-full-teacher-l` | 特徵 + 類別 + 框 | 0.514 | 0.309 | **−5.1** |

按天氣（mAP50-95）：

| Run | 霧 | 雨 | 雪 | 沙塵 |
|---|---|---|---|---|
| `teacher-l` | 0.434 | 0.413 | 0.609 | 0.448 |
| `student-colab` | 0.340 | 0.364 | 0.522 | 0.440 |
| `distill-feat-teacher-l` | 0.303 | 0.363 | 0.551 | 0.358 |
| `distill-full-teacher-l` | 0.332 | 0.386 | 0.511 | 0.355 |

解讀：

- **Teacher 問題改善咗：** YOLO26l 對 Colab 對照組高 13.9 點 mAP50，之前 YOLO26m 對本機 student 只高 1.2 點。兩組唔同機，唔可以直接相減。
- **第一輪蒸餾係負面結果：** 兩種都差過對照組，沙塵跌得最多。
- **可能原因（推論，未證實）：** 特徵蒸餾 loss 開頭約 12.7，偵測 loss 只有約 3.5，學生可能顧住模仿 teacher 而學唔好偵測。框蒸餾 loss 只有約 0.003–0.005，幾乎冇作用。
- **一個 seed 未可以下結論：** 同一個普通 student、同一個 seed，本機 0.405、Colab 0.360，差 4.5 點，同蒸餾嘅差距差唔多大。所以 Colab 結果只可以同 Colab 對照組比。

**第二輪（2026-12-24）：減輕蒸餾，三個 seed。** fold 0、50 epoch、seed 0–2、`last.pt`，8 個新 student 全部完成，冇錯誤（對照組 seed 0 沿用第一輪）。跑之前定好嘅標準：平均 mAP50-95 要高過對照組 > 1 點，兼且 > seed 之間嘅 std。

| Run | 係乜 | mAP50 | mAP50-95 | 同對照組比（mAP50-95） | 過唔過標準 |
|---|---|---|---|---|---|
| `student-colab` | 對照組：冇蒸餾 | 0.573 ± 0.018 | 0.362 ± 0.011 | — | — |
| **`distill-cls-teacher-l`** | **只蒸餾類別** | **0.613 ± 0.010** | **0.393 ± 0.002** | **+3.0** | **過** |
| `distill-feat05-teacher-l` | 只蒸餾特徵，λ = 0.5 | 0.570 ± 0.007 | 0.360 ± 0.008 | −0.3 | 唔過 |

逐個 seed 嘅 mAP50-95：

| Run | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| `student-colab` | 0.360 | 0.353 | 0.375 |
| `distill-cls-teacher-l` | 0.395 | 0.390 | 0.393 |
| `distill-feat05-teacher-l` | 0.364 | 0.365 | 0.350 |

按天氣（mAP50-95，三個 seed 平均 ± std）：

| Run | 霧（62 張） | 雨（40 張） | 雪（41 張） | 沙塵（67 張） |
|---|---|---|---|---|
| `student-colab` | 0.350 ± 0.009 | 0.360 ± 0.051 | 0.555 ± 0.029 | 0.467 ± 0.032 |
| `distill-cls-teacher-l` | 0.357 ± 0.008 | 0.380 ± 0.012 | 0.572 ± 0.012 | 0.488 ± 0.035 |
| `distill-feat05-teacher-l` | 0.339 ± 0.020 | 0.387 ± 0.031 | 0.555 ± 0.016 | 0.438 ± 0.036 |

解讀：

- **類別蒸餾有效（fold 0）：** 三個 seed 都贏對照組（+3.5、+3.7、+1.9 點），係 Plan B 第一個正面結果。
- **特徵蒸餾冇幫助：** λ 由 6 減到 0.5 之後唔再明顯拖低成績，但都冇提升，停止再調。
- **按天氣唔好逐種落結論：** 類別蒸餾嘅平均喺四種天氣都高啲，但每種得 40–67 張圖，差距都細過其中一組嘅 std。
- **未可以講到盡：** fold 0 同時用嚟揀設定，數字可能偏樂觀；要用 fold 1–4 確認。
- **本機普通 student（seed 0）有 0.405，高過 Colab 類別蒸餾嘅 0.393。** 兩邊嘅 GPU 同 PyTorch 版本唔同（本機 2.11.0、Colab 2.14.1），原因未證實；報告要寫明，而且只可以 Colab 對 Colab 比較。

**下一輪（notebook 已整好，未跑）：** fold 1–4，每個 fold 一個 YOLO26l teacher，再加對照組同類別蒸餾各 3 個 seed（4 個 teacher + 24 個 student，L4 估計約 5 小時）。**預定標準：** 四個 fold 嘅平均升幅 > 1 點 mAP50-95，兼且 > fold 之間升幅嘅 std；唔過就寫「冇明顯分別」。

### 5.7 Phase 3 初步結果：Plan A attention（2026-12-23/24，本機，seed 0，50 epoch）

| Run | mAP50 | mAP50-95 | 對 baseline（mAP50-95） | 參數 | crab AP50 |
|---|---|---|---|---|---|
| `baseline-50ep` | 0.597 | 0.344 | — | 2.391 M | 0.000 |
| `cbam-a`（Phase 2） | 0.601 | 0.353 | +0.8 | 2.490 M | 0.000 |
| `eca-a` | 0.599 | 0.346 | +0.2 | 2.391 M | 0.000 |
| `simam-a` | 0.605 | 0.344 | 0.0 | 2.391 M | 0.000 |
| **`ca-a`** | 0.601 | **0.366** | **+2.2** | 2.404 M | 0.000 |

- **`ca-a`（Coordinate Attention）係暫時唯一差距大過 1 點嘅模組**（mAP50-95 +2.2，mAP50 只 +0.4），但只有一個 seed，未可以叫「改進」。Baseline 同 `ca-a` 嘅 seed 1、2 已排隊，跑完先用 claim rule 判斷。
- `cbam-a`、`eca-a`、`simam-a` 全部差距都細過 1 點。
- Attention 同樣救唔返 crab，同 D14（泛化失敗）一致。

### 5.8 Phase 3 初步結果：Plan D 邊緣分支 E3（2026-12-24，本機，seed 0，50 epoch）

COD10K / CAMO：

| 指標 | E2（冇邊緣分支） | E3（加邊緣分支） |
|---|---|---|
| S-measure ↑ | 0.851 / 0.852 | 0.850 / 0.849 |
| E-mean ↑ | 0.908 / 0.907 | 0.909 / 0.898 |
| Weighted F ↑ | 0.740 / 0.795 | 0.739 / 0.789 |
| MAE ↓ | 0.0286 / 0.0542 | 0.0289 / 0.0567 |
| Boundary F ↑ | 0.396 / 0.421 | 0.397 / 0.417 |

- **E3 未能測試邊緣引導（2026-12-25 更正）：** E3 個邊緣分支冇 edge loss，亦冇接落 mask 輸出，所以設計上唔可能改善 mask。E2 同 E3 嘅差距（S-measure 最多 0.003、E-mean 最多 0.009）只反映兩次訓練之間嘅波動，唔可以寫成「邊緣分支冇幫助」。
- **真正測試係 E4（加 edge loss）同 E5（再加 gating）**，未跑；已整好 Colab notebook，同 E2 對照組喺同一種 GPU 跑。

### 5.9 Phase 3 初步結果：Plan C 新模組（2026-12-24，本機，seed 0，50 epoch，640 px）

| Run | mAP50 | mAP50-95 | AP_small | GFLOPs |
|---|---|---|---|---|
| `baseline`（seed 0） | 0.291 | 0.159 | 0.083 | 5.39 |
| `baseline`（3 seed 平均） | 0.295 ± 0.003 | 0.161 ± 0.002 | 0.084 ± 0.002 | 5.39 |
| `dysample` | 0.293 | 0.162 | 0.085 | 5.41 |
| `wfusion` | 0.294 | 0.161 | 0.084 | 5.39 |
| `cbam` | 0.294 | 0.162 | 0.084 | 5.39 |
| `eca` | 0.295 | 0.163 | 0.084 | 5.39 |
| `simam`、`ca` | 未完 | 未完 | 未完 | — |

- **四個模組同 baseline 都冇明顯分別**，差距全部喺 baseline 三個 seed 嘅波動附近。
- 對比之下，input 轉 960 px 令 AP_small 由 0.084 升到 0.138（5.3），仍然係 Plan C 最有效嘅改動。

### 5.10 Phase 3 而家跑到邊（2026-12-24 17:36）

| 次序 | Run | 狀態 |
|---|---|---|
| 1–3 | A `eca-a`、`simam-a`、`ca-a` | 完成 |
| 4 | D `E3` | 完成 |
| 5–8 | C `dysample`、`wfusion`、`cbam`、`eca` | 完成 |
| 9 | C `simam` | 訓練中 |
| 10 | C `ca` | 排隊 |
| 11–14 | A `baseline-50ep` 同 `ca-a`，seed 1、2 | 排隊（Phase 3 跑完自動開始） |

如果中途停咗，用以下指令繼續（會跳過已完成嘅 run）：

```powershell
.venv\Scripts\python.exe runs\phase3Queue.py
```

```powershell
.venv\Scripts\python.exe runs\planASeedsQueue.py
```

兩個檔案都被 git 忽略，只喺本機有。`simam-a` 同 `ca-a` 中途停過一次，訓練時間紀錄偏短，唔好引用。

---

## 6. 評估設計（Ch 3D Evaluation plan 用）

**方法論：build-and-test，quantitative experimental。** 每個 plan 嘅 baseline 係控制組、proposed method 係實驗組，只改方法，其他（split、image size、epochs、augmentation、pretrained、Ultralytics 版本）全部固定。

| Plan | 假設 | 控制組 | 實驗組 | 主要指標 |
|---|---|---|---|---|
| A | Attention（同增強）改善水底偵測，唔跌穿 30 FPS | `yolo26n` | U1–U4 最好嗰個 | Brackish mAP@0.5:0.95 |
| B | 蒸餾令細 student 追返部分 teacher 準確度 | 單獨訓練 `yolo26n` | `yolo26n` + 蒸餾 | mAP@0.5:0.95，5 fold |
| C | 多尺度融合、attention、NWD 改善細物件 | `yolo26n` | S6 合併模型 | VisDrone val AP_small |
| D | 邊緣引導改善偽裝分割，尤其邊界 | E1 | 完整 CamoEdge（E6） | COD10K / CAMO S-measure |

**Claim rule：** 三個 seed 平均差 > 1 mAP 點**兼** > 任一組 std，先叫「改進」；否則寫「冇明顯分別」。負面結果照報。

**非功能需求：** ≥ 30 FPS（`common/benchmark.py`）；輕量（每行記參數同 GFLOPs）；可重現（組員 fresh clone 重現一行結果同開 demo）；可 resume；數據條款（`git ls-files` 檢查冇 dataset、冇 B/C 權重）。

**用戶評估（計劃，未做）：** 8–12 個組外人；開 demo、每個 tab 上載圖、切換 baseline/proposed、webcam、搵一個失敗例子；量 task success、時間、SUS 問卷、10 對圖盲選 A/B；三條開放問題。**要先問 supervisor 使唔使 ethics / consent form。**

---

## 7. 點樣使用呢個程式

全部喺 repo 根目錄、用 `.venv` 執行。完整指令見 `cmd.md`。

### 7.1 安裝（一次）

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements-local.txt
```

檢查 GPU（應該印 `True` 同 GPU 名）：

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
```

### 7.2 準備數據集

```powershell
python -m weather.prepareDawn --download-to weather/dataset --output weather/dataset/dawn
```

```powershell
python -m underwater.prepareBrackish --output underwater/dataset
```

VisDrone 第一次訓練 Plan C 時 Ultralytics 會自己下載；COD10K + CAMO 要手動下載 SINet 嘅兩個 zip（指令喺 `cmd.md` 嘅 Datasets 一節）。

### 7.3 訓練

四個 plan 嘅 Phase 1 baseline（順序跑，即時顯示輸出，log 寫去 `runs/logs/`）：

```powershell
.venv\Scripts\python.exe -m scripts.trainAllPlans --epochs 50 --project runs
```

Phase 2 quick wins：

```powershell
.venv\Scripts\python.exe -m scripts.trainAllPlans --phase 2 --epochs 50 --project runs
```

只跑某幾個 plan：

```powershell
.venv\Scripts\python.exe -m scripts.trainAllPlans --epochs 50 --project runs --plans B D
```

單獨跑一個 plan（例子）：

```powershell
python -m underwater.train --variant cbam-a --seed 0 --epochs 50 --data underwater/dataset/brackish/dataset.yaml --project runs
```

```powershell
python -m smallobject.train --variant baseline --imgsz 960 --batch 8 --seed 1 --epochs 50 --project runs
```

```powershell
python -m camoedge.train --experiment E2 --dataset camoedge/dataset/camo --seed 0 --epochs 50 --project runs
```

同一條指令再跑一次會 **resume** 未完嘅 run、**跳過**已完成嘅 run。

### 7.4 睇結果

- 每次 run 自動加一行去 `results/<task>.csv`，圖去 `results/plots/<task>/`。
- 多 seed mean ± std：`python -m common.summariseResults`（參數見 `cmd.md` 嘅 Results and plots）。

### 7.5 Demo

```powershell
python -m demo.app
```

開 http://127.0.0.1:7860，四個 tab（水底、天氣、細物件、偽裝）。即時 webcam：

```powershell
python demo/webcam.py
```

### 7.6 測試

```powershell
python -m pytest -q
```

---

## 8. Interim report 每章用乜資料（對應 Topic 7）

| 章節 | 用呢份文件邊度 | 仲要做 |
|---|---|---|
| Abstract（≤ 200 字） | §1 | 寫 |
| Ch 1 Introduction | §1；proposal 1.1–1.3 | 加一段講改動：Brackish 按片段重分（D13）、全部改喺本地 GPU 訓練 |
| Ch 2 Literature review | proposal 2.1–2.2（26 個 reference） | 加新 paper，每篇連返用佢嘅 plan |
| Ch 3A Requirements | proposal 3.2；§6 非功能需求 | 按 Phase 1 結果更新 |
| Ch 3B System design | §3.1–3.3 | 每個 method 一張圖；demo UI screenshot；講明冇 database |
| Ch 3C Implementation issues | §3.4、§3.5 | 直接用 |
| Ch 3D Evaluation plan | §6 | 直接用 |
| Preliminary results | §4、§5（連 5.5 速度、5.6 蒸餾、5.7–5.9 Phase 3） | 標明係 one-seed 探索數字（除 Plan C input size 同 Plan B 第二輪蒸餾）；蒸餾要寫明只係 fold 0 |
| Appendix A Progress report | §2、§9 | 每項連返 objective，寫 % 完成 |
| Appendix B Revised plan | §10 | 抄 `plans/06-middle-stage-schedule.md` 第 2 節（week 4 起） |
| Appendix C1–C4 個人報告 | — | **每個組員自己寫**（唔好代寫，亦唔好作會議紀錄） |

可以放入報告嘅圖（全部喺 `results/plots/`）：

- A：`underwater/underwater_baseline-50ep-seed0_confusion-matrix-normalised_*.png`（crab 全部變 background）、`underwater_cbam-a-seed0_training-results_*.png`
- A（Phase 3）：`underwater/underwater_eca-a-seed0_*.png`、`underwater_simam-a-seed0_*.png`、`underwater_ca-a-seed0_*.png`
- B（蒸餾）：`weather/weather_student-colab-fold0-seed0_by-weather_*.png` 對 `weather_distill-feat-teacher-l-fold0-seed0_by-weather_*.png`、`weather_distill-full-teacher-l-fold0-seed0_by-weather_*.png`
- B：`weather/weather_teacher-fold0-seed0_by-weather_*.png`、`weather_student-fold0-seed0_by-weather_*.png`
- B（第二輪蒸餾）：`weather_distill-cls-teacher-l-fold0-seed*_by-weather_*.png`（仲喺 Google Drive，未搬入 repo）
- C：`smallobject/smallobject_baseline@960-seed0_training-results_*.png` 對 `smallobject_baseline-seed0_training-results_*.png`
- D：`camoedge/camoedge_E1-seed0_training-results_*.png`、`camoedge_E2-seed0_training-results_*.png`、`camoedge_E3-seed0_training-results_*.png`

---

## 9. 進度（Appendix A 草稿，% 係估計，交之前要團隊確認）

| Phase | 內容 | 狀態 |
|---|---|---|
| 0 | 共用代碼、YOLO26 檢查、測試 | 完成 |
| 1 | 數據集 + baseline（四個 plan） | 完成（一個 seed，50 epoch） |
| 2 | Quick wins | 完成（seed 0）；Plan C input size 已有 3 seed |
| 3 | 新模組（attention、蒸餾 feature、DySample、邊緣分支） | **進行中**：A 三個 attention 模組完成（seed 0）；B 特徵蒸餾完成（冇幫助）；C 六個模組完成四個；D `E3` 完成 |
| 4 | 自訂訓練目標（turbidity、head 蒸餾、NWD、edge loss） | 代碼已寫；**B 類別蒸餾喺 fold 0 三個 seed 有效（+3.0 點）**，`full` 跑咗一次（負面）；其餘未跑 |
| 5 | 3 seed 最終 run、ablation | 未開始 |
| 6 | 壓縮、export、速度 | `quantise.py` INT8 smoke test 成功；`prune.py` 未完成；A、B、C 嘅 baseline FPS 已量（全部 ≥ 30）；**Plan D 未量** |
| 7 | Demo + 報告 | Demo app 四個 tab 行得到；proposal 初稿完成（PR #5） |

---

## 10. 未解決問題同下一步

**未決定（`plans/decisions.md`）：** D6 準確度目標、D7 A/B/D 負責人（只知道 Plan C = Ku Sui Ki）、D8 權重放邊、D10 報告用邊個 split；D11、D13、D14 係「proposed，團隊要確認」。

**已知問題：**
- Plan A crab AP 一直係 0（D14：train 圖 95 % 配對到，val 圖 0 %，模型記住位置）。
- Plan B 類別蒸餾只喺 fold 0 證實，fold 1–4 未跑；本機同 Colab 嘅普通 student 差 4.5 點（seed 0），原因未明（5.6）。
- Plan A `ca-a` 嘅提升只有一個 seed（5.7）；其他 attention 模組冇明顯提升。
- Plan D 邊緣引導未測試：E3 設計上唔會影響 mask，要睇 E4、E5（5.8）。
- Plan C 新模組喺 640 px 暫時冇明顯分別（5.9）。
- Plan C P2 head 暫時差過 baseline；960 px 速度過關，但團隊未決定係咪全部轉 960 px，而 Phase 3 Plan C run 全部用 640 px。
- 結果行配對唔睇 epoch 數（Phase 5 之前要修）。
- Repo 嘅四本 plan notebook 未喺 Colab 跑過；冇 `test` split 嘅 detection 數字；Plan D 冇速度數字。
- 2026-12-23/24 嘅新結果行（`results/*.csv`）、圖同 Plan A、D 權重未 commit；Plan B 第二輪嘅結果行同圖仲喺 Google Drive。

**時間表（`plans/06-middle-stage-schedule.md`）：**

| 日期 | 做乜 |
|---|---|
| 而家 → 2027-01-03 | 完成 G2；團隊開會定 D6–D8、D10；決定 Plan C image size；跑 Plan B fold 1–4；跑完 Plan A `ca-a` 三 seed 同 Plan C 剩低嘅 Phase 3 run |
| 01-04 → 01-16 | 寫 interim report；晚上跑 Phase 3 |
| **01-16** | **交 interim report** |
| 01-17 → 01-31 | Phase 3 新模組；準備 demo（每 tab 一張圖、baseline 對 best-so-far、webcam）；綵排兩次 |
| **02-05 前** | **Interim demo**（每個組員答自己部分） |
| 02-28 | Prototype freeze |
| 03 月 | 3 seed 最終 run、速度、用戶評估 |
| 04-16 / 04-30 週 | Final presentation / final report |

**Demo Q&A 預備（每條一個負責人）：** 點解用 YOLO26 唔用舊版 YOLO；點解偵測唔到 crab（A）；點解換大 teacher、點解類別蒸餾有效而特徵蒸餾冇效（B）；AP_small 點解咁低、P2/NWD 應該改變啲乜（C）；點解用分割唔用 box（D）；有冇 30 FPS；點解要重分 Brackish split。
