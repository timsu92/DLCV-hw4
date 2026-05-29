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
| 8 | + TTA / ensemble | 推論增益 | | |
| 9 | （對照）soft 類別條件化注入 PGM | 離散類別下顯式條件化是否更佳 | | |

## 對應 config flag

- `model.use_freq`、`model.use_photometric`、`model.use_degmap`
- `data.p_synth`、`data.cross_weather`
- `loss.w_fft`、`loss.w_edge`、`loss.w_msssim`、`loss.w_cls`、`loss.w_degmap`
