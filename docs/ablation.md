# 消融實驗追蹤

逐項加上修改、量測 val PSNR，作為 report 證據鏈。對應 config flag 可逐項開關。

| # | 設定 | 假設 | Val PSNR | 備註 |
|---|---|---|---|---|
| 1 | vanilla PromptIR（use_freq/use_photometric/use_degmap=false, p_synth=0, loss 僅 charbonnier）| baseline | | |
| 2 | + 跨天氣物理增強（p_synth=0.5, cross_weather=true）| 擴增獨立場景、強化盲還原 | | |
| 3 | + 多項損失（fft/edge/msssim）| 高頻/結構監督 | | |
| 4 | + 漸進解析度 + 兩階段微調 | 貼合 256 測試解析度 | | |
| 5 | + 頻率感知 block（use_freq=true）| 分離雨條高頻/veiling 低頻 | | |
| 6 | + 全域光度校正 + prompt CE（use_photometric=true, w_cls>0）| 顯式反轉 a·clean+b、prompt 更可分 | | |
| 7 | + 退化圖輔助頭（use_degmap=true, w_degmap>0）| 空間定位退化 | | |
| 8 | + 4-flip TTA | 推論增益 | rain 26.09 / snow 28.51 / **all 27.30**（mean，+0.47 vs 無 TTA 26.84）| `infer.tta=true`，純翻轉 self-ensemble |
| 8b | （對照）天氣分流幾何 x8（雨 x4 / 雪 x8 含轉置）| 雪各向同性，加旋轉視圖應增益 | rain 26.09 / snow **28.46** / all 27.28（mean，−0.03 vs #8）| ❌ **否決**，雪反而 −0.05 dB（轉置 OOD，詳見下方）|
| 9 | （對照）soft 類別條件化注入 PGM | 離散類別下顯式條件化是否更佳 | | |

## 負結果：天氣分流幾何 self-ensemble（x8）

**假設**：雪是各向同性退化，TTA 加入 90° 轉置視圖（x8）應比純翻轉（x4）更佳；雨保留垂直先驗仍用 x4。用 prompt 分類頭以保守門檻 `P(snow)>0.7` 分流。

**實測**（`bench_tta.py`，val 160 張，第二輪 best.ckpt，mean PSNR）：

| mode | rain | snow | overall |
|------|------|------|---------|
| none | 25.47 | 28.20 | 26.84 |
| flip4（x4） | 26.09 | 28.51 | 27.30 |
| geo（雨 x4 / 雪 x8） | 26.09 | **28.46** | 27.28 |

**結論：否決。** 轉置視圖讓雪 mean **降 0.05 dB**。根因不是退化各向同性與否，而是**模型訓練分布**：訓練刻意排除 90° 旋轉，且自然影像有方向先驗（天空/重力），故轉置任何影像對模型都是 OOD。保守門檻成功保護了雨（rain 兩者完全相同 26.09，無誤判傷害）。**繳交維持 4-flip TTA。**

> 工具：`src/dlcv_hw4/scripts/bench_tta.py`（none/flip4/geo 三模式逐天氣 mean+median）；
> 視圖機制：`engine/inference.py` 的 `self_ensemble_forward`/`choose_views`（保留供記錄）。

## 對應 config flag

- `model.use_freq`、`model.use_photometric`、`model.use_degmap`
- `data.p_synth`、`data.cross_weather`
- `loss.w_fft`、`loss.w_edge`、`loss.w_msssim`、`loss.w_cls`、`loss.w_degmap`
