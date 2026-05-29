"""全域光度校正 head：從全域特徵預測 per-channel (a,b)，反轉 degraded≈a*clean+b。

校正：clean_hat ≈ (degraded - b) / a。輸出 (corrected, ab(B,3,2))。
"""
import torch
import torch.nn as nn


class PhotometricHead(nn.Module):
    def __init__(self, in_ch=3, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden, in_ch * 2, 1),
        )

    def forward(self, x):
        params = self.net(x).view(x.size(0), x.size(1), 2)  # (B,3,2)
        a = torch.sigmoid(params[..., 0]) * 1.0 + 0.4        # a∈[0.4,1.4]
        b = torch.sigmoid(params[..., 1]) * 1.0               # b∈[0,1]（值域已 0-1）
        a = a[:, :, None, None]
        b = b[:, :, None, None]
        corrected = torch.clamp((x - b) / a, 0.0, 1.0)
        ab = torch.stack([a.squeeze(-1).squeeze(-1), b.squeeze(-1).squeeze(-1)], dim=-1)
        return corrected, ab
