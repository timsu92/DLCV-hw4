# NYCU Computer Vision 2026 HW4

- Student ID: 314551101
- Name: 蘇胤翔

## Introduction

This project tackles **blind image restoration** for rain and snow degradations, based on the [PromptIR](https://arxiv.org/abs/2306.13090) architecture extended with several task-specific improvements.

### Architecture

The model is a 4-stage UNet (channel dims 48 → 96 → 192 → 384) with the following additions:

- **Prompt Blocks** — lightweight learnable prompts injected at each decoder stage, enabling the model to adapt its restoration strategy per degradation type (rain vs. snow) without explicit labels at inference time.
- **PhotometricHead** — a shallow CNN that predicts per-channel affine parameters (a, b) at the input, pre-correcting the global brightness/contrast shift introduced by rain/snow haze before the main UNet processes the image.
- **FrequencyBlock** — operates in the FFT domain at the bottleneck to suppress structured frequency artifacts (e.g., rain streaks) that are difficult to remove purely in the spatial domain.
- **DegradationMapHead** — predicts a spatial degradation intensity map at the output, used as an auxiliary supervision signal to guide the network toward heavier-degraded regions.

### Training Strategy

- **Multi-component loss**: Charbonnier (pixel) + FFT (frequency) + Sobel edge + MS-SSIM (perceptual) + classification + degradation map auxiliary losses.
- **Progressive patch training**: three stages with patch sizes 128 → 192 → 256 and decreasing learning rate, allowing early stages to learn coarse structure and later stages to refine fine-grained details.
- **Synthetic augmentation**: 50% of training batches use procedurally synthesized rain/snow (`p_synth=0.5`) to expand scene diversity, blended with real paired data via a photometric corruption model.
- **Test-Time Augmentation (TTA)**: predictions are averaged over horizontal flips and rotations to stabilize output quality.

## Environment Setup

```bash
uv sync --locked
```

## Usage

### Training

```bash
uv run python -m dlcv_hw4.scripts.train --config configs/default.yaml
```

### Inference

```bash
uv run python -m dlcv_hw4.scripts.predict_npz --config configs/default.yaml --ckpt best.ckpt --out pred.npz
```

## Performance Snapshot

![performance snapshot](performance_snapshot.png)
