"""估計退化的全域光度仿射 (a,b) 與加性層統計，輸出 degradation_stats.json。"""
import numpy as np


def fit_affine(clean, degraded):
    """穩健最小平方擬合 degraded ≈ a*clean + b（全通道一起）。回傳 (a, b)。"""
    x = clean.reshape(-1).astype(np.float64)
    y = degraded.reshape(-1).astype(np.float64)
    a, b = np.polyfit(x, y, 1)
    return float(a), float(b)


def summarize_pairs(pairs):
    """pairs: [(clean(H,W,3), degraded(H,W,3)), ...] 值域 0-255。"""
    a_list, b_list, pos_frac = [], [], []
    for clean, degraded in pairs:
        a, b = fit_affine(clean, degraded)
        a_list.append(a)
        b_list.append(b)
        resid = degraded - (a * clean + b)
        pos_frac.append(float((resid > 30).mean()))
    return {
        "a": [float(np.mean(a_list)), float(np.std(a_list))],
        "b": [float(np.mean(b_list)), float(np.std(b_list))],
        "additive_pos_frac": [float(np.mean(pos_frac)), float(np.std(pos_frac))],
    }
