# DLCV HW4 — PromptIR Rain/Snow Restoration

## Introduction

單一 PromptIR-based 盲模型，同時還原雨/雪退化影像。在 PromptIR (Restormer-based 4-level UNet + prompt blocks) 之上疊加：頻率感知 block、全域光度校正 head、prompt 雨/雪輔助監督、退化圖預測輔助頭；資料端以校正式跨天氣物理增強（將雪加到雨場景、雨加到雪場景），訓練採漸進解析度 + 兩階段（多損失→純 Charbonnier）+ DataParallel/AMP/EMA，推論用翻轉 TTA 與 ensemble。

## Environment Setup

```bash
uv sync
```

需要 NVIDIA GPU（CUDA 12.8 wheels）。測試可在 CPU 跑：`uv run pytest`。

## Usage

退化合成參數 `degradation_stats.json` 由 `scripts/tune_synth.py` 目視校準後 commit 於 repo（非自動產生）。檢視真實 vs 合成對照：`uv run python -m dlcv_hw4.scripts.tune_synth --weather rain`。

```bash
# 1) 訓練（自動使用所有可見 GPU）
uv run python -m dlcv_hw4.scripts.train --config configs/default.yaml

# 2) 產生繳交檔 pred.npz
uv run python -m dlcv_hw4.scripts.predict_npz --ckpt results/<timestamp>/best.ckpt --out pred.npz

# 3) Report 視覺化（training curve / confusion matrix / 還原樣例）
uv run python -m dlcv_hw4.scripts.visualize --run-dir results/<timestamp>
```

## Performance Snapshot

| Model | Val PSNR (dB) |
|---|---|
| (填入最終結果) | |
