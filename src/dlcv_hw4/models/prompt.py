"""PromptIR 的 Prompt Block：PGM 生成 input-conditioned prompt、PIM 與特徵互動。

回傳 (調變後特徵, prompt-weights)；prompt-weights 供雨/雪輔助分類使用。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import TransformerBlock


class PromptBlock(nn.Module):
    def __init__(self, dim, prompt_len=5, prompt_size=16, num_heads=4, ffn_expansion=2.66):
        super().__init__()
        self.prompt_param = nn.Parameter(torch.randn(1, prompt_len, dim, prompt_size, prompt_size))
        self.linear = nn.Linear(dim, prompt_len)
        self.conv = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        # PIM：concat(特徵, prompt) → 降維 → TransformerBlock
        self.reduce = nn.Conv2d(dim * 2, dim, 1, bias=False)
        self.interact = TransformerBlock(dim, num_heads, ffn_expansion)

    def forward(self, x):
        b, c, h, w = x.shape
        emb = x.mean(dim=(2, 3))                       # GAP → (B,C)
        weights = F.softmax(self.linear(emb), dim=1)   # (B, prompt_len)
        prompt = weights[..., None, None, None] * self.prompt_param  # (B,L,C,ps,ps)
        prompt = prompt.sum(dim=1)                      # (B,C,ps,ps)
        prompt = F.interpolate(prompt, size=(h, w), mode="bilinear", align_corners=False)
        prompt = self.conv(prompt)
        fused = self.reduce(torch.cat([x, prompt], dim=1))
        return self.interact(fused), weights
