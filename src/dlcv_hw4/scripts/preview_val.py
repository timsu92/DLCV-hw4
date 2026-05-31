"""驗證集逐天氣 worst/median/best 還原預覽。

用法（儲存靜態 6×3 網格圖）:
  uv run python -m dlcv_hw4.scripts.preview_val \
      --config configs/retrain.yaml \
      --ckpt   results/20260531-032704/best.ckpt \
      --out-dir results/val_preview_v2

互動視窗（需要本機 display）:
  ... --interactive

Interactive controls:
  ← / →  (or ↑ / ↓)   prev / next image (1×3 single view)
  digits + Enter       jump to image #N (dict-sorted, 1-indexed)
  Backspace / Delete   erase last digit
  G / Esc              return to 6×3 grid
"""
import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# 互動模式需要在 pyplot import 前切換 backend
_interactive = "--interactive" in sys.argv
import matplotlib  # noqa: E402

matplotlib.use("TkAgg" if _interactive else "Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..data.dataset import PairedRestorationDataset
from ..engine.config import load_config
from ..engine.inference import tta_forward
from ..engine.validate import build_samples
from ..models.promptir import PromptIR

# ── 評估 ─────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_val(model, cfg, device, tta):
    """回傳兩個 list（依 deg_fn 字典序排序）:
    all_recs : 所有 val 樣本 [(psnr, weather_int, deg_t, out_t, clean_t, deg_fn), ...]
    grid_recs: [rain_worst, rain_med, rain_best, snow_worst, snow_med, snow_best]
    """
    clean_dir = os.path.join(cfg["data"]["root"], "clean")
    deg_dir   = os.path.join(cfg["data"]["root"], "degraded")
    _, val_s  = build_samples(clean_dir, cfg["data"]["val_ratio"], cfg["data"]["seed"])

    # 依 deg_fn 字典序排序
    val_s_sorted = sorted(val_s, key=lambda s: s[1])

    val_ds = PairedRestorationDataset(
        deg_dir, clean_dir, val_s_sorted, cfg["data"]["stats"],
        patch=256, p_synth=0.0, train=False, seed=0,
    )
    loader = DataLoader(val_ds, batch_size=1, num_workers=2)

    all_recs = []
    for i, batch in enumerate(loader):
        deg   = batch["degraded"].to(device)
        clean = batch["clean"]                     # (1,3,H,W)
        w     = int(batch["weather"][0])
        out   = tta_forward(model, deg)[0].clamp(0, 1).cpu() if tta else \
                model(deg)["out"][0].clamp(0, 1).cpu()
        mse   = torch.mean((out - clean[0]) ** 2).clamp_min(1e-10)
        psnr  = float(-10 * torch.log10(mse))
        deg_fn = val_s_sorted[i][1]
        all_recs.append((psnr, w, deg[0].cpu(), out, clean[0], deg_fn))
        if (i + 1) % 20 == 0:
            print(f"  evaluated {i+1}/{len(val_ds)}", flush=True)

    # 6 grid picks: [rain_worst, rain_med, rain_best, snow_worst, snow_med, snow_best]
    grid_recs = []
    for wid in (0, 1):
        recs = sorted([r for r in all_recs if r[1] == wid], key=lambda r: r[0])
        n = len(recs)
        grid_recs.extend([recs[0], recs[n // 2], recs[-1]])

    return all_recs, grid_recs


# ── 繪圖工具 ──────────────────────────────────────────────────────────────────

_W_NAME = {0: "rain", 1: "snow"}
_COL_TITLES = ["degraded", "restored", "clean"]


def _to_arr(t):
    return t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()


def _resize_window(fig, w_in, h_in):
    """Change both the figure size and the OS window size (best-effort)."""
    fig.set_size_inches(w_in, h_in)
    try:
        dpi = fig.get_dpi()
        fig.canvas.manager.resize(int(w_in * dpi), int(h_in * dpi))
    except Exception:
        pass


def _draw_row(axes_row, rec, row_label):
    """將 rec=(psnr, w, deg, out, clean, fn) 畫進 axes_row[0..2]，左側加行標籤。"""
    psnr, _, deg, out, clean, fn = rec
    imgs = [deg, out, clean]
    for c, (ax, img) in enumerate(zip(axes_row, imgs)):
        ax.imshow(_to_arr(img))
        ax.axis("off")
    axes_row[0].set_ylabel(
        f"{row_label}\n{Path(fn).name}\n{psnr:.2f} dB",
        rotation=0, ha="right", va="center",
        labelpad=70, fontsize=7,
    )


def draw_grid(fig, grid_recs):
    _resize_window(fig, 10, 14)
    fig.clf()
    row_labels = [
        "rain worst", "rain median", "rain best",
        "snow worst", "snow median", "snow best",
    ]
    axes = fig.subplots(6, 3)
    for c, title in enumerate(_COL_TITLES):
        axes[0, c].set_title(title, fontsize=9)
    for r, (rec, label) in enumerate(zip(grid_recs, row_labels)):
        _draw_row(axes[r], rec, label)
    fig.subplots_adjust(left=0.18, hspace=0.05, wspace=0.02)
    fig.canvas.draw_idle()


def draw_single(fig, rec, idx, total, hint=""):
    _resize_window(fig, 12, 4)
    fig.clf()
    psnr, w, deg, out, clean, fn = rec
    axes = fig.subplots(1, 3)
    for c, (ax, img) in enumerate(zip(axes, [deg, out, clean])):
        ax.imshow(_to_arr(img))
        ax.axis("off")
        ax.set_title(_COL_TITLES[c], fontsize=9)
    title = (f"[{idx+1}/{total}]  {_W_NAME[w]}  {Path(fn).name}  "
             f"PSNR={psnr:.2f} dB")
    if hint:
        title += f"  |  {hint}"
    fig.suptitle(title, fontsize=9)
    fig.subplots_adjust(wspace=0.02)
    fig.canvas.draw_idle()


# ── 靜態存圖 ──────────────────────────────────────────────────────────────────

def save_grid(grid_recs, out_path):
    fig = plt.figure(figsize=(10, 14))
    row_labels = [
        "rain worst", "rain median", "rain best",
        "snow worst", "snow median", "snow best",
    ]
    axes = fig.subplots(6, 3)
    for c, title in enumerate(_COL_TITLES):
        axes[0, c].set_title(title, fontsize=9)
    for r, (rec, label) in enumerate(zip(grid_recs, row_labels)):
        _draw_row(axes[r], rec, label)
    fig.subplots_adjust(left=0.18, hspace=0.05, wspace=0.02)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"saved grid → {out_path}")


# ── 互動模式 ──────────────────────────────────────────────────────────────────

_HINT_SINGLE = "← →  prev/next    digits+Enter  jump    G/Esc  grid"
_HINT_GRID   = "← →  open single view    digits+Enter  jump"


def run_interactive(all_recs, grid_recs):
    fig = plt.figure(figsize=(10, 14))
    state = {"mode": "grid", "idx": 0, "buf": ""}
    total = len(all_recs)

    def _set_jump_hint(extra=""):
        msg = f"Jump to #: {state['buf']}_ (1–{total})"
        if extra:
            msg += f"    {extra}"
        fig.suptitle(msg, fontsize=9)
        fig.canvas.draw_idle()

    def _clear_buf_and_redraw():
        """Clear digit buffer and redraw the current view cleanly."""
        state["buf"] = ""
        if state["mode"] == "grid":
            draw_grid(fig, grid_recs)
        else:
            draw_single(fig, all_recs[state["idx"]], state["idx"], total, _HINT_SINGLE)

    def on_key(event):
        m, idx, buf = state["mode"], state["idx"], state["buf"]
        k = event.key

        # ── digit accumulation (both modes) ──────────────────────────────────
        if k and len(k) == 1 and k.isdigit():
            state["buf"] += k
            _set_jump_hint()
            return

        if k in ("backspace", "delete"):
            if buf:
                state["buf"] = buf[:-1]
                if state["buf"]:
                    _set_jump_hint()
                else:
                    _clear_buf_and_redraw()
            return

        if k == "enter":
            if buf:
                n = int(buf) - 1   # 1-indexed input
                state["buf"] = ""
                if 0 <= n < total:
                    state["mode"] = "single"
                    state["idx"] = n
                    draw_single(fig, all_recs[n], n, total, _HINT_SINGLE)
                else:
                    # out of range: show error in title, stay in current view
                    if m == "grid":
                        draw_grid(fig, grid_recs)
                        fig.suptitle(f"#{n+1} out of range (1–{total}) — try again",
                                     fontsize=9, color="red")
                        fig.canvas.draw_idle()
                    else:
                        draw_single(fig, all_recs[idx], idx, total,
                                    f"#{n+1} out of range (1–{total}) — try again")
            return

        # ── navigation (no pending digit buffer) ─────────────────────────────
        if buf:
            # non-digit, non-Enter pressed with buffer active → clear buffer
            _clear_buf_and_redraw()
            return

        if m == "grid":
            if k in ("left", "right", "up", "down"):
                state["mode"] = "single"
                state["idx"] = 0 if k in ("right", "down") else total - 1
                draw_single(fig, all_recs[state["idx"]], state["idx"], total, _HINT_SINGLE)
            elif k == "escape":
                draw_grid(fig, grid_recs)

        else:  # single
            if k in ("left", "up"):
                state["idx"] = (idx - 1) % total
                draw_single(fig, all_recs[state["idx"]], state["idx"], total, _HINT_SINGLE)
            elif k in ("right", "down"):
                state["idx"] = (idx + 1) % total
                draw_single(fig, all_recs[state["idx"]], state["idx"], total, _HINT_SINGLE)
            elif k in ("g", "G", "escape"):
                state["mode"] = "grid"
                draw_grid(fig, grid_recs)

    fig.canvas.mpl_connect("key_press_event", on_key)
    draw_grid(fig, grid_recs)
    plt.show()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="驗證集逐天氣 worst/median/best 還原預覽")
    ap.add_argument("--config",      default="configs/retrain.yaml")
    ap.add_argument("--ckpt",        required=True)
    ap.add_argument("--out-dir",     default="results/val_preview")
    ap.add_argument("--no-tta",      action="store_true")
    ap.add_argument("--interactive", action="store_true",
                    help="開啟互動視窗（需要本機 display）")
    args = ap.parse_args()

    cfg    = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = PromptIR(**cfg["model"])
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    model.to(device).eval()

    print("evaluating val set …")
    all_recs, grid_recs = evaluate_val(model, cfg, device, tta=not args.no_tta)

    # 逐天氣摘要
    for wid, wname in ((0, "rain"), (1, "snow")):
        recs = [r for r in all_recs if r[1] == wid]
        psnrs = [r[0] for r in recs]
        n = len(psnrs)
        print(f"  {wname} (n={n})  min={min(psnrs):.2f}  "
              f"median={sorted(psnrs)[n//2]:.2f}  max={max(psnrs):.2f}")

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "val_grid.png")
    save_grid(grid_recs, out_path)

    if args.interactive:
        run_interactive(all_recs, grid_recs)


if __name__ == "__main__":
    main()
