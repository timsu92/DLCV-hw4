# HW4 Report Design Spec
_Date: 2026-06-02 | Student ID: 314551101_

## Goal

Produce `314551101_HW4.pdf` — an academic-style PDF report in English satisfying the HW4 grading rubric (12pt content + 3pt additional experiments), generated from a single `report/report.html` via Chromium headless print-to-PDF.

---

## Deliverables

| File | Purpose |
|------|---------|
| `report/report.html` | Source of truth — all content, CSS, embedded figures |
| `report/figures/` | Generated charts (matplotlib PNGs) |
| `314551101_HW4.pdf` | Final PDF output at project root |

---

## Format

- **Language**: English (required; −5 pt penalty if not followed)
- **Page size**: A4, margins 20mm
- **Font**: Noto Serif (body), Noto Sans (headings) via Google Fonts
- **Figures**: embedded as `<img>` with relative paths; each with a `Figure N.` caption
- **References**: numbered `[1]`, `[2]`, … inline citations; reference list at end
- **GitHub link**: displayed as subtitle directly below the report title

---

## HTML → PDF Toolchain

```bash
# Install Chromium (one-time)
apt-get install -y chromium

# Generate PDF
chromium --headless --disable-gpu \
  --print-to-pdf=314551101_HW4.pdf \
  --print-to-pdf-no-header \
  file:///project/report/report.html
```

Fallback (no Chromium): `weasyprint report/report.html 314551101_HW4.pdf`

---

## Figures to Generate (`report/figures/`)

| Filename | Content | Source data |
|----------|---------|-------------|
| `val_psnr_stages.png` | Line chart: val PSNR per val checkpoint across all 3 stages for v2 and v3 | `results/20260531-032704/history.json`, `results/20260601-032235/history.json` |
| `version_comparison.png` | Grouped bar chart: v1/v2/v3/v4 final stage val PSNR (all/rain/snow) | Hardcoded from docs |
| `training_loss.png` | Stage 0 epoch Charbonnier loss for v2 vs v3 vs v4 (3 lines) | Each run's `history.json` epoch_log |

Figures to reuse from `results/` (copy into `report/figures/`):

| Source | Usage |
|--------|-------|
| `results/20260531-032704/training_curve.png` | V2 multi-loss training curve |
| `results/20260531-032704/confusion_matrix.png` | Weather classification confusion matrix |
| `results/20260531-032704/restoration_samples.png` | Visual restoration samples (v2) |
| `results/tune_rain.png` | clean \| REAL rain \| OUR synth (3-column) |
| `results/tune_snow.png` | clean \| REAL snow \| OUR synth (3-column) |

---

## Report Sections

### Title block
```
HW4: Unified Rain/Snow Image Restoration with PromptIR
GitHub: https://github.com/timsu92/DLCV-hw4        ← subtitle
314551101
```

### 1. Introduction (~180 words)

- Task: recover clean images from rain or snow degradation; test set has no weather label.
- Approach: single PromptIR model + auxiliary weather classifier + multi-stage progressive training.
- Highlight that "blind" multi-weather restoration is non-trivial: the model must identify and remove heterogeneous degradation without explicit conditioning at inference.
- Road-map sentence: §2 method, §3 experiments, §4 results.

### 2. Method (~650 words)

**2.1 Dataset Analysis and Preprocessing**
- 1600 rain + 1600 snow paired images; 5% scene-level val split (scene-level = same clean background never split across train/val).
- Rain residual L1 = 0.2047 vs snow 0.0448 (4.57× imbalance) → structural reason why per-sample weighting alone is insufficient.
- Key finding: MD5 hash of clean images reveals **rain has only 300 unique backgrounds** (each repeated ~5–6×) vs snow 1:1. This is masked by sequential filename numbering.
- Degradation model: `degraded = a·clean + b + degradation_layer` (rain a=0.845, b=73; snow a=0.891, b=26, in 0–255 domain).

**2.2 Synthetic Data Augmentation**
- `p_synth=0.5`: each training sample has 50% chance of using online synthetic degradation.
- `cross_weather=True`: synthetic samples flip weather type 50% of the time — this gives rain training access to 1600 diverse snow backgrounds, compensating for rain's 300-scene limitation.
- Two generations of synth:
  - _Old (v1/v2/v3)_: global affine `a·clean+b` fog — structurally wrong but photometrically calibrated.
  - _New R1+S1 (v4)_: explicit parallel rain streaks (off-canvas sampling, Gaussian cross-section, per-streak brightness jitter) + elliptical snowflakes (dual-peak radius distribution, alpha-over compositing). Visually matched to real degradation via iterative visual tuning (`scripts/tune_synth.py`).
- `p_synth` schedule: 0.5 → 0.5 → 0.0 across stages (stage 2 pure real fine-tuning; see Exp. D).

**2.3 PromptIR Architecture**
- Encoder-decoder with Multi-Dconv Head Transposed Attention (MDTA) and Gated-Dconv Feed-Forward Network (GDFN) blocks [1].
- **Prompt mechanism**: learnable weather-type prompts encoded alongside the image features; enables a single model to handle multiple degradation types without explicit test-time labels.
- **Key contribution of PromptIR**: the prompt is conditioned on features extracted from the input itself (no external label needed at test time), making the restoration truly blind.
- **Our modifications**:
  - `FrequencyBlock`: FFT-based frequency decomposition in encoder/decoder to explicitly separate high-frequency rain streaks from low-frequency veiling.
  - `PhotometricHead`: predicts the global affine parameters (a, b) to explicitly invert the `a·clean+b` photometric transform.
  - `DegMapHead`: auxiliary spatial degradation map prediction to guide localized restoration.
  - `WeatherClassifier`: CE-supervised auxiliary head; its logits also inform TTA routing.
- Total parameters: dim=48 → 35.6 M; dim=64 (v3) → 52.92 M.

**2.4 Loss Functions**

| Term | Weight | Stage |
|------|--------|-------|
| Charbonnier | 1.0 | all |
| FFT | 0.02 | 0/1 |
| Edge (Sobel) | 0.03 | 0/1 |
| MS-SSIM | 0.05 | 0/1 |
| CE (weather cls) | 0.05 | 0/1 |
| DegMap L1 | 0.05 | 0/1 |

Stage 2 switches to pure Charbonnier to align with PSNR-based evaluation.

**2.5 Training Pipeline**
- 3-stage progressive resolution: 128 → 192 → 256 patch size.
- Each stage inherits weights from the prior stage; LR: 2e-4 → 1e-4 → 5e-5 with warmup + cosine.
- DDP on 2× RTX 3080Ti (12 GB each); EMA decay=0.999; effective batch size = 16 throughout.
- Inference: load EMA weights; 4-flip TTA (horizontal + vertical self-ensemble, +0.47 dB on val).

### 3. Additional Experiments (~700 words)

Each experiment follows the rubric structure: **hypothesis → modification → result → implication**.

**Exp. A — Large Snowflake Synthesis**
- _Hypothesis_: default synthetic snowflakes have radius 1–2 px; the model never sees large flakes during training → fails to remove them at test time.
- _Modification_: add a large-flake distribution (radius 3–5 px, large_frac=0.12) to the snowflake generator.
- _Result_: snow_best 36.6 → 40.0 dB (+3.4 dB); large persistent snow spots eliminated on visual inspection.
- _Implication_: synthetic data must cover the tail of the degradation distribution, not just the typical case.

**Exp. B — Per-class Loss Reweighting**
- _Hypothesis_: rain residual is 4.57× stronger than snow → in a balanced 50/50 batch, snow gradients are overwhelmed by rain → model underfits snow.
- _Modification_: multiply the Charbonnier loss by 3× for snow samples (weighted average preserves per-sample LR scale).
- _Result_: rain-snow PSNR gap narrowed from 5.07 → 2.74 dB; snow improved more than rain as expected.
- _Implication_: per-class gradient balancing is more principled than sample-count balancing for heterogeneous degradation.

**Exp. C — Photometric Head Supervision**
- _Hypothesis_: the PhotometricHead's scale parameter a is unconstrained → optimizer exploits it to arbitrarily rescale the output → color explosion (a as low as 0.4 observed).
- _Modification_: constrain a ∈ [0.7, 1.3]; add a supervised L1 loss anchoring (a, b) to oracle values computed from each image pair.
- _Result_: color distortion on rain_worst eliminated; rain_worst 18.1 → 19.9 dB.
- _Implication_: auxiliary prediction heads without bounded targets can degrade rather than help; proper supervision is essential.

**Exp. D — Stage 2 Pure-Real Fine-tuning (p_synth = 0)**
- _Hypothesis_: using synthetic data in stage 2 exposes the model to out-of-distribution examples at 256 px resolution where the test set is entirely real → hurts final PSNR.
- _Modification_: set `p_synth = 0.0` in stage 2 only; stages 0/1 retain `p_synth = 0.5`.
- _Result_: +3.2 dB jump in stage 2; stage 2 epoch 10 already surpasses the full first-round final PSNR (25.49).
- _Implication_: staged curriculum with final pure-real fine-tuning is critical for PSNR-evaluated restoration.

**Exp. E — Model Capacity Scaling (dim 48 → 64)**
- _Hypothesis_: residual high-frequency softening in median samples is caused by insufficient feature dimension (model capacity bottleneck).
- _Modification_: increase `dim` 48 → 64 (+49% parameters: 35.6 M → 52.92 M); all other settings held constant to isolate the effect.
- _Result_: +0.20 dB overall (rain +0.33, snow +0.07); private test 28.31 → 28.53 dB. Both improvements are marginal relative to parameter cost.
- _Implication_: capacity is not the binding bottleneck; rain scene diversity (300 unique) and synth realism are more limiting.

**Exp. F — Test-Time Augmentation: Flip×4 vs. Geometric×8**
- _Hypothesis_: snow degradation is spatially isotropic; adding 90° rotation views in TTA (geometric×8) should improve snow PSNR without harming directional rain.
- _Modification_: weather-conditional TTA routing (P(snow) > 0.7 → ×8 with transposes; else ×4).
- _Result_: flip×4 gives +0.47 dB; geo×8 gives snow −0.05 dB relative to flip×4 (rain unchanged).
- _Implication_: natural images have orientation priors (gravity, sky placement); rotation augmentation was excluded during training, making transposed views OOD regardless of degradation isotropy.

**Exp. G — Rain Scene Diversity Analysis**
- _Hypothesis_: rain's inferior PSNR vs. snow (~2.7 dB gap after all other fixes) is caused by data diversity, not model capacity.
- _Method_: compute MD5 hash of every clean image in the rain training set; group duplicates.
- _Finding_: 1600 rain files contain only 300 unique backgrounds (each repeated 5–6× with different rain overlays). Snow: 1600 unique. This 1:5.3 diversity gap cannot be fixed by model scaling.
- _Implication_: `cross_weather` synthetic augmentation is load-bearing for rain; removing it would collapse rain diversity to 300 scenes.

**Exp. H — New Synthesis Strategy R1+S1 (Partial)**
- _Hypothesis_: the old global-haze synthesis is structurally wrong (whole-image fog ≠ real rain = local spatial haze + streaks); replacing it with physically motivated R1+S1 should improve rain restoration.
- _Result_: stage 0/1 val PSNR is ~1 dB below v2 despite more realistic synth; stage 2 (ep30/100) val=26.11 (still rising, v2 ep100 = 26.84).
- _Analysis_: the new synth (a=1.4/b=−17 for rain) creates a harder train/test domain gap than the old synth. Within the same epoch budget, the model cannot bridge this larger gap in stages 0/1. Stage 2 pure-real fine-tuning partially recovers, but truncated training prevented observing the final ceiling.
- _Implication_: more visually accurate synthesis is not always better training signal within a fixed epoch budget; the benefit of scene diversity may require longer stage 0/1 training to materialize.

### 4. Results (~300 words)

**Table 1** — Cross-version comparison:

| Version | dim | Synth | Stage 2 ep | Val PSNR | Private PSNR |
|---------|-----|-------|-----------|----------|-------------|
| v1 | 48 | old haze | 100 | 25.49 | — |
| v2 (A/B/C/D) | 48 | old haze | 100 | 26.84 | 28.31 |
| v3 | 64 | old haze | 60 | 27.04 | **28.53** |
| v4 (R1+S1) | 48 | new | 30/100 | 26.11 | 27.14 |

**Figure captions**:
- Fig 1: Val PSNR progression across stages (v2 vs v3, per val checkpoint)
- Fig 2: Grouped bar: final val PSNR by version (all / rain / snow)
- Fig 3: Stage 0 Charbonnier loss curves (v2 vs v3 vs v4) — shows v4 starts lower due to harder synth distribution
- Fig 4: V2 multi-loss training curve (existing `training_curve.png`)
- Fig 5: Weather classification confusion matrix (existing `confusion_matrix.png`)
- Fig 6: Visual restoration samples — rain/snow best/median/worst (existing `restoration_samples.png`)
- Fig 7: Synthetic vs. real comparison for rain (tune_rain.png)
- Fig 8: Synthetic vs. real comparison for snow (tune_snow.png)

**Narrative**: v2's A/B/C/D modifications account for the bulk of improvement (+1.34 dB). Capacity scaling (v3) contributes a modest +0.20 dB. The new synthesis (v4) requires further training to evaluate definitively. The final submission (v3, 28.53 dB private) is reported.

### 5. References

```
[1] V. Potlapalli et al., "PromptIR: Prompting for All-in-One Blind Image Restoration,"
    NeurIPS 2023.
[2] GitHub repository: https://github.com/timsu92/DLCV-hw4
```

---

## Implementation Notes

1. **Chart generation script**: `report/gen_figures.py` — reads history JSON files, outputs PNG to `report/figures/`.
2. **Figure copy script**: inline in `gen_figures.py` using `shutil.copy`.
3. **HTML structure**: one `<article>` per section; `@media print` CSS handles page breaks.
4. **CSS**: no JavaScript required; all rendering static.
5. **Build command**: `python report/gen_figures.py && chromium --headless ...`

---

## Self-Review Checklist

- [x] No TBD or placeholder sections
- [x] All figures listed with source data
- [x] Experiment structure follows rubric (hypothesis + result + implication)
- [x] Student ID 314551101 in title and filename
- [x] GitHub link in subtitle
- [x] English throughout
- [x] References include PromptIR paper and GitHub
- [x] Private test PSNR (v3 = 28.53 dB) featured as best result
