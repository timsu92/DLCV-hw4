"""頻率感知 block：rFFT → 複數 1x1 學習頻譜濾波 → irFFT，殘差加回。"""
import torch
import torch.nn as nn
from .layers import LayerNorm


class FrequencyBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = LayerNorm(dim)
        # 複數頻譜：實/虛部各一條 1x1（合併為 2*dim 通道處理）
        self.freq_conv = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 2, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim * 2, 1, bias=False),
        )
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm(x)
        # FFT 強制 fp32：cuFFT 在 half precision 下只支援 2 的次方尺寸（如 192/8=24 會報錯），
        # 且頻譜運算用 fp16 會有損精度。故在此關閉 autocast 並轉 fp32。
        in_dtype = y.dtype
        dev_type = x.device.type
        with torch.autocast(device_type=dev_type, enabled=False):
            y = y.float()
            spec = torch.fft.rfft2(y, norm="ortho")  # 複數 (B,C,H,W//2+1)
            spec = torch.cat([spec.real, spec.imag], dim=1)
            spec = self.freq_conv(spec)
            real, imag = spec.chunk(2, dim=1)
            spec = torch.complex(real, imag)
            y = torch.fft.irfft2(spec, s=(h, w), norm="ortho")
        return x + self.proj(y.to(in_dtype))
