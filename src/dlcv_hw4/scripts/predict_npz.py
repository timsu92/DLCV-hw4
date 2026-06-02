"""對 test 影像推論並輸出 pred.npz（key=檔名, value=(3,H,W) uint8）。"""
import argparse
import os
import numpy as np
import torch
from PIL import Image

from ..engine.inference import tta_forward
from ..models.promptir import PromptIR
from ..engine.config import load_config


@torch.no_grad()
def restore_to_npz(model, test_dir, out_path, device="cuda", tta=True):
    model.to(device).eval()
    result = {}
    for fn in sorted(os.listdir(test_dir)):
        if not fn.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        img = np.asarray(Image.open(os.path.join(test_dir, fn)).convert("RGB"))
        x = torch.from_numpy(img.copy()).float().permute(2, 0, 1)[None] / 255.0
        x = x.to(device)
        # 4-view 翻轉 TTA：val 實驗證明天氣分流 x8 旋轉視圖對雪反而略降（轉置為 OOD），
        # 故維持純翻轉的 self-ensemble（見 bench_tta.py / docs §7）。
        out = tta_forward(model, x) if tta else model(x)["out"]
        arr = (out[0].clamp(0, 1) * 255.0).round().byte().cpu().numpy()  # (3,H,W)
        result[fn] = arr
    np.savez(out_path, **result)
    print(f"wrote {out_path} ({len(result)} images)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test-dir", default="data/test/degraded")
    ap.add_argument("--out", default="pred.npz")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    model = PromptIR(**cfg["model"])
    state = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    restore_to_npz(model, args.test_dir, args.out, device, tta=not args.no_tta)


if __name__ == "__main__":
    main()
