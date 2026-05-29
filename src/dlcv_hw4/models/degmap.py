"""退化圖預測頭：從特徵預測退化位置圖（sigmoid），並用其作 soft 空間注意力 gate。"""
import torch
import torch.nn as nn


class DegradationMapHead(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.pred = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 2, 3, padding=1), nn.GELU(),
            nn.Conv2d(in_ch // 2, 1, 1),
        )

    def forward(self, feat):
        deg_map = torch.sigmoid(self.pred(feat))      # (B,1,H,W)
        gated = feat * (1.0 + deg_map)                 # soft gate：退化處放大還原力度
        return deg_map, gated
