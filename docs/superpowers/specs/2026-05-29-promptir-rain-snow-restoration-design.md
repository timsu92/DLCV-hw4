# PromptIR 雨/雪影像還原 — 設計文件

- **日期**：2026-05-29
- **任務**：DLCV HW4 — Image Restoration（單一模型同時去雨、去雪）
- **評分指標**：PSNR（隱藏私有 leaderboard）
- **目標**：穩定超越 strong baseline，並超過目前第一名 PSNR 33.01
- **硬性限制**：必須使用 PromptIR；不得使用外部資料；不得使用預訓練權重（從頭訓練）；必須修改 PromptIR 元件並在 report 說明。

---

## 1. 資料集分析（已實證）

對 `data/` 全量分析得到的事實，作為後續所有設計的依據：

### 1.1 乾淨場景結構

| 類別 | 退化檔數 | 不重複乾淨場景 | 結構 |
|---|---|---|---|
| Rain | 1600 | **300** | 200 場景 × 5 變體 + 100 場景 × 6 變體 |
| Snow | 1600 | **1600** | 每張皆獨立場景 |
| Rain ∩ Snow（共用乾淨圖）| — | **0** | 完全不相交 |

- 雨天每個乾淨場景被施加 5–6 種不同的雨；變體索引相隔 300（場景 *k* = `rain-k, rain-(k+300), …`）。
- **沒有任何乾淨圖同時擁有雨與雪** → 跨天氣資料增強具充分根據。
- **每張圖僅單一天氣**（全雨或全雪，不並存）；單張雨圖內雨在空間上大致均勻，無乾淨子區域、無前景/後景之分。

### 1.2 退化模型（120 對影像擬合 `degraded ≈ a·clean + b`）

| 類別 | 對比 a | 亮度 b | 線性吻合 R² | 亮化像素(>30) | 殘差最大 |
|---|---|---|---|---|---|
| Rain | 0.84 ± 0.14 | +73 ± 34 | 0.60 | 66% | ~216 |
| Snow | 0.89 ± 0.07 | +27 ± 18 | 0.93 | 13% | ~229（純白雪點）|

結論：退化 = **全域光度變換（壓對比 a<1、提亮 b>0，即 veiling/霧感）+ 加性亮點圖層**（雨＝密集方向性條紋；雪＝稀疏白點）。雨的 veiling 強烈、含大量高頻條紋（R² 低）；雪近似「光度位移 + 稀疏白點」（R² 高）。

> **Report 視覺化**：上述退化分析需在 report 以圖表呈現 —— (a,b) 分布直方圖（分雨/雪）、殘差直方圖、合成 vs 真實的統計比對圖（§4.1 校正腳本一併輸出）。

> 設計含義：要做出與資料集一致的合成增強，**必須同時複製光度層與加性層**，只貼條紋/雪花會偏離分布。

### 1.3 測試集

- `data/test/degraded/0.png … 99.png`，256×256，無天氣標籤，但每張確為單一天氣（雨或雪）。

---

## 2. 目標與策略

- **定位**：分階段「先穩再衝」。核心層先穩定超過 33.01；衝刺層（TTA、ensemble）再加碼。
- **最大槓桿**：跨天氣物理增強（§4），可把去雨的獨立場景由 300 擴增至 ~1900。

---

## 3. 程式架構

於 `src/` **乾淨重寫** PromptIR（不 vendor 官方 repo）：完全掌控、易改元件、無授權/預訓練疑慮、最符合「不只是 clone」。

```
src/
  models/
    transformer.py     # MDTA、GDFN、TransformerBlock
    prompt_block.py     # PGM、PIM、PromptBlock（含 prompt 二分類頭）
    frequency.py        # 修改③ 頻率感知 block（FFT 分支）
    photometric.py      # 修改④ 全域光度校正 head
    degradation_map.py  # 退化圖預測輔助頭 + soft 空間注意力
    promptir.py         # 4 層 UNet 主體，組裝以上元件
  data/
    dataset.py          # PairedDataset、線上合成混合
    split.py            # 場景級 train/val 切分（防洩漏）
    synth.py            # 校正式退化合成器（光度層 + 加性層）
    calibrate.py        # 掃描真實配對估計退化參數分布
  losses/
    losses.py           # Charbonnier、FFT、Edge(Sobel)、MS-SSIM、CE、退化圖 L1
  engine/
    train.py            # DDP + AMP + 漸進解析度 + 兩階段訓練 + EMA
    validate.py         # 場景級驗證、PSNR
    inference.py        # TTA（翻轉）、ensemble
  scripts/
    calibrate_degradation.py   # 產生 degradation_stats.json 並比對合成 vs 真實
    train.py                   # CLI 進入點
    predict_npz.py             # 產生 pred.npz
configs/
  *.yaml              # 超參設定
```

各模組單一職責、可獨立測試。每個元件需可回答：做什麼、怎麼用、依賴誰。

---

## 4. 修改⑤ — 資料分析驅動的跨天氣物理增強（核心，最大槓桿）

### 4.1 校正（`scripts/calibrate_degradation.py`）

掃描全部真實配對，分雨/雪各自估計並輸出 `degradation_stats.json`：

- **光度層**：每對穩健擬合 per-channel 仿射 `degraded ≈ a·clean + b`，收集 (a,b) 分布。
- **加性層**：殘差 `R = degraded − (a·clean + b)` 取正值部分，估計：
  - 雨：條紋角度（≤15°、1–3 方向）、長度、密度、強度直方圖（全圖均勻）。
  - 雪：白點大小、密度、亮度（可達 ~255）分布。
- **一致性驗證**：印出合成 vs 真實的統計比對（均值差、>30 亮化比例、殘差直方圖），確認合成不偏離資料集分布。

### 4.2 線上合成（`src/data/synth.py`）

給乾淨圖 C，隨機選天氣 → 取樣 (a,b) 與加性層 → `degraded = clip(a·C + b + layer, 0, 255)`。
- **跨天氣**：對 300 個雨場景施加合成雪、對 1600 個雪場景施加合成雨。
- **每張僅單一天氣**（符合 §1.1）。
- 合成同時產生**精確加性層 mask**，供退化圖輔助頭（§7）使用。
- 真實訓練配對（原始資料集）沒有精確 mask，但**有乾淨圖**，故用每張各自擬合的 `(â, b̂)` 算 `degraded −(â·clean+b̂)` 正值殘差作 pseudo-GT mask（詳見 §7）。

### 4.3 混合策略

每筆訓練樣本以機率 `p_synth`（預設 0.5）選擇：真實配對 vs 線上合成。可於 config 調整。

### 4.4 幾何增強

- **採用**：random crop、水平翻轉、垂直翻轉（皆使雨仍近垂直、≤15°）。
- **禁止**：90°/transpose 旋轉（會使雨水平、破壞「雨從天而降」先驗）。旋轉僅在純雪樣本選用（預設關）。
- **不採用**：CutMix、CutBlur、MixUp（會製造不存在的乾淨子區域或非物理疊加，與單張圖均勻退化先驗衝突）。
- **color jitter**：預設關；最多在合成「前」對乾淨圖做極輕微亮度抖動（可選）。

---

## 5. 修改①③④ — 模型

主體保持論文設定：4 層 UNet、blocks `[4,6,6,8]`、3 個 prompt block、N=5 prompt components、MDTA + GDFN transformer block。疊加：

### 5.1 修改③ — 頻率感知 block（核心）

在較深層 TransformerBlock 旁加一條 Fourier 分支：`rFFT → 複數 1×1 conv（學習頻譜濾波）→ irFFT`，殘差加回。全域感受野、線性成本，針對雨條高頻與 veiling 低頻的分離。放置層數寫進 config。

### 5.2 修改④ — 全域光度校正 + prompt 輔助監督（核心）

- **光度校正 head**：從全域池化特徵預測 per-channel `(â, b̂)`，先反轉全域仿射再進 UNet 殘差細修（對應 §1.2 退化結構）。
- **prompt 二分類輔助頭**：於 PGM 的 prompt-weight 上接雨/雪分類頭，用真實 + 合成的天氣標籤做 CE 監督，使 prompt-weight 對退化類型更可分（強化 PromptIR 核心貢獻）。
  - **推論預設保持盲**（分類頭僅作訓練正則，推論可丟棄）。
  - **消融實驗**：將「soft 類別後驗（機率，非 argmax）注入 PGM」作為對照組，實測對 PSNR 的影響；report 記錄假設與結果。

---

## 6. 修改① — 損失函數（核心）

base 採 **Charbonnier**（`√(x²+ε²)`，≈L1 但更平滑，對 PSNR 略優）。

| 項目 | 預設權重 | Stage 2 微調 |
|---|---|---|
| Charbonnier（base）| 1.0 | ✅ 保留 |
| FFT（`L1(|FFT|)`）| 0.02 | ✕ 關 |
| Edge（`L1(Sobel(pred), Sobel(gt))`）| 0.03 | ✕ 關 |
| MS-SSIM（`1 − MS-SSIM`）| 0.05 ~ 0.1 | ✕ 關 |
| prompt CE | 0.05 | ✕ 關 |
| 退化圖 L1 | 0.05 | ✕ 關 |

所有權重寫進 config 可調。

> 說明：veiling 為低頻、雨條為高頻；FFT loss 匹配整體頻譜，Edge loss 專打高頻邊緣，兩者互補。MS-SSIM 為小權重正則，因比賽指標是純 PSNR、MS-SSIM 不直接最大化 PSNR。

---

## 7. 退化圖預測輔助頭（核心）

- **GT 來源**：
  - 合成樣本：用已知加性層 `L`（精確 mask）。
  - 真實訓練配對：成對資料**有乾淨圖**，對每張各自穩健擬合 `(â, b̂)`，取 `degraded −(â·clean+b̂)` 正值殘差作 pseudo-GT mask。此 mask 較 noisy → **退化圖 loss 對真實配對可給較低權重**（config 可調），合成樣本維持全權重。
  - 測試集無乾淨圖、亦不需 mask GT（輔助頭於推論時自行預測）。
- **預測**：從退化輸入預測退化圖（測試時無乾淨圖）→ 學會從輸入本身定位退化。
- **用途**：(a) 監督式輔助 loss（多任務正則）；(b) 預測圖作 soft 空間注意力調變 decoder 特徵，告訴模型「哪裡該還原」。對稀疏雪點特別有益。

---

## 8. 修改② — 訓練（核心）

- **硬體**：2× RTX 3080 Ti（各 12 GB），DDP + AMP；必要時 gradient checkpointing。
- **漸進解析度**：128 → 192 → 256，最後在原生 256 微調貼合測試解析度。
- **兩階段 loss**：
  - **Stage 1**（128→192 主訓練）：全部 loss（§6）。
  - **Stage 2**（256 原生微調，最後若干 epoch）：**僅 Charbonnier**，純像素保真衝 PSNR。
- **最佳化**：AdamW、EMA 權重。LR 排程採 **linear warmup → cosine annealing**（從頭訓練 transformer 用 warmup 穩定早期；peak 2e-4，annealing 至小 min LR）。Stage 2 微調用較小 peak LR + 短 warmup 再 cosine。warmup 步數與 min LR 寫進 config。
- **場景級驗證切分**（`src/data/split.py`）：雨以「場景」為單位整組留出（連同 5–6 變體），雪留出獨立場景，**嚴禁同一乾淨場景跨 train/val**，避免洩漏導致 PSNR 虛高。

---

## 9. 推論與繳交（核心 + 衝刺）

- **TTA**：原圖 + 水平 + 垂直 + 水平垂直 共 4 view 推論後平均。
- **Ensemble（衝刺層）**：EMA 權重 + 最佳 ckpt，或 2 個略不同模型平均。
- **輸出**（`scripts/predict_npz.py`）：對 `data/test/degraded` 全圖（256²）推論，輸出 `pred.npz`，key = 原檔名（如 `'0.png'`）、value = `(3, H, W)` uint8。

---

## 10. 執行紀錄與產出佈局

**entry-point 設計**：`scripts/train.py`、`engine/validate.py`、`scripts/predict_npz.py`（及對應 CLI）皆以 **config（YAML）+ 命令列參數覆寫** 驅動，方便每次調整超參/訓練方式後直接執行；執行時自動建立 `results/<timestamp>/` 並把所有產出寫入其中。validate / inference 可用 `--run-dir results/<timestamp>` 或 `--ckpt <path>` 指向先前訓練產出。

每次執行於 `results/<timestamp>/` 下保存：

- `config.yaml`（解析後完整超參）
- git commit hash + 啟動指令
- train/val log（含 PSNR 曲線）
- checkpoints（含 EMA）
- 推論時的 `pred.npz`

`.gitignore` 排除 `results/`、`data/`、checkpoint（題目規定繳交不可含 data/ckpt）。

---

## 11. 消融計畫（衝 33.01 的證據鏈）

逐項加上、量測 val PSNR，作為 report 的實驗依據：

1. vanilla PromptIR（baseline）
2. + ⑤ 跨天氣物理增強
3. + ① 多項損失（Charbonnier + FFT + Edge + MS-SSIM）
4. + ② 漸進解析度 + 兩階段微調
5. + ③ 頻率感知 block
6. + ④ 全域光度校正 + prompt 輔助監督
7. + 退化圖輔助頭
8. + TTA / ensemble（衝刺）
9. （對照）④ soft 類別條件化注入 PGM

---

## 12. 程式品質與 report

- **品質**：PEP8 + lint；模組化、可獨立測試。
- **README**：Introduction / Environment Setup / Usage / Performance Snapshot。
- **report**（PDF、英文）：對每項修改記錄「假設 → 為何可能有效 → 實驗結果與意涵」；闡述 PromptIR 核心貢獻；正確引用論文。

---

## 13. 待後續決定（不阻擋本 spec）

- `src/` 內各檔的細部介面與內容（使用者將另行指定）。
- 各超參的最終數值（將於訓練中迭代）。
