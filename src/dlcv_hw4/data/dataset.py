"""成對還原資料集：真實配對 vs 線上合成混合，含翻轉裁切增強。"""
import json
import os
import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .synth import synthesize

_WEATHER = {"rain": 0, "snow": 1}


def _load(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32)


class PairedRestorationDataset(Dataset):
    """samples: [(weather_str, degraded_fn, clean_fn, weather_id), ...]"""

    def __init__(self, degraded_dir, clean_dir, samples, stats_path,
                 patch=128, p_synth=0.5, real_map_weight=0.5,
                 cross_weather=True, train=True, seed=0):
        self.dd, self.cd = degraded_dir, clean_dir
        self.samples = samples
        self.patch = patch
        self.p_synth = p_synth
        self.real_map_weight = real_map_weight
        self.cross_weather = cross_weather
        self.train = train
        with open(stats_path) as f:
            self.stats = json.load(f)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _resize(im, p):
        """放大到 p×p；對任意通道數安全（含單通道 mask 的 (H,W,1)）。"""
        if im.ndim == 3 and im.shape[2] == 1:
            r = np.array(Image.fromarray(im[..., 0].astype(np.uint8)).resize((p, p)),
                         dtype=np.float32)
            return r[..., None]
        return np.array(Image.fromarray(im.astype(np.uint8)).resize((p, p)),
                        dtype=np.float32)

    def _crop(self, *imgs):
        h, w = imgs[0].shape[:2]
        p = self.patch
        if h < p or w < p:  # 僅當影像「小於」patch 才需放大；相等時走裁切取全圖
            return [self._resize(im, p) for im in imgs]
        if self.train:
            y = self.rng.integers(0, h - p + 1)
            x = self.rng.integers(0, w - p + 1)
        else:
            y = (h - p) // 2
            x = (w - p) // 2
        return [im[y:y + p, x:x + p] for im in imgs]

    def _flip(self, imgs):
        if self.train and self.rng.random() < 0.5:
            imgs = [im[:, ::-1].copy() for im in imgs]
        if self.train and self.rng.random() < 0.5:
            imgs = [im[::-1, :].copy() for im in imgs]
        return imgs  # 僅水平/垂直翻轉，無 90 度旋轉（保雨向）

    def __getitem__(self, idx):
        weather_str, deg_fn, clean_fn, wid = self.samples[idx]
        clean = _load(os.path.join(self.cd, clean_fn))
        use_synth = self.train and self.rng.random() < self.p_synth
        if use_synth:
            weather = weather_str
            if self.cross_weather and self.rng.random() < 0.5:
                weather = "snow" if weather_str == "rain" else "rain"
            degraded, mask = synthesize(clean, weather, self.stats, self.rng)
            wid = _WEATHER[weather]
            map_weight = 1.0
            final_weather = weather
        else:
            degraded = _load(os.path.join(self.dd, deg_fn))
            a, b = self.stats[weather_str]["photometric"]["a"], self.stats[weather_str]["photometric"]["b"]
            mask = np.clip(degraded.mean(2) - (a * clean.mean(2) + b), 0, 255)
            map_weight = self.real_map_weight
            final_weather = weather_str
        # 光度頭監督目標：反轉 degraded=a·clean+b 的 (a, b/255)（逐天氣校正均值）
        photo_target = (self.stats[final_weather]["photometric"]["a"],
                        self.stats[final_weather]["photometric"]["b"] / 255.0)

        clean, degraded, mask = self._crop(clean, degraded, mask[..., None])
        mask = mask[..., 0] if mask.ndim == 3 else mask
        clean, degraded, mask = self._flip([clean, degraded, mask])

        to_t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float() / 255.0
        return {
            "degraded": to_t(degraded).permute(2, 0, 1),
            "clean": to_t(clean).permute(2, 0, 1),
            "weather": int(wid),
            "deg_map": to_t(mask)[None, ...],
            "map_weight": float(map_weight),
            "photo_target": torch.tensor(photo_target, dtype=torch.float32),
        }
