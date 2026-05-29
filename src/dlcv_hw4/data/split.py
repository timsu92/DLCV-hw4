"""場景級資料切分：同一乾淨場景的所有變體不得跨 train/val。"""
import hashlib
import os
import random
from collections import defaultdict


def _img_hash(path):
    from PIL import Image
    import numpy as np
    arr = np.asarray(Image.open(path).convert("RGB"))
    return hashlib.md5(arr.tobytes()).hexdigest()


def group_by_scene(clean_dir, prefix):
    """回傳 {scene_hash: [檔名,...]}，依乾淨圖內容分組。"""
    groups = defaultdict(list)
    for fn in sorted(os.listdir(clean_dir)):
        if fn.startswith(prefix) and fn.lower().endswith((".png", ".jpg", ".jpeg")):
            groups[_img_hash(os.path.join(clean_dir, fn))].append(fn)
    return dict(groups)


def scene_level_split(groups, val_ratio, seed):
    """回傳 (train, val)，元素為 (scene_hash, [檔名,...])。整組分配，無洩漏。"""
    scenes = sorted(groups.items())
    rng = random.Random(seed)
    rng.shuffle(scenes)
    n_val = max(1, round(len(scenes) * val_ratio))
    return scenes[n_val:], scenes[:n_val]
