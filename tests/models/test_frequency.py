import pytest
import torch
from dlcv_hw4.models.frequency import FrequencyBlock


def test_frequency_block_shape_and_grad():
    x = torch.randn(2, 48, 16, 16, requires_grad=True)
    blk = FrequencyBlock(dim=48)
    y = blk(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None


def test_frequency_block_nonpow2_size():
    # 非 2 的次方尺寸（如 192/8=24）必須可運作（fp32 FFT 路徑）
    x = torch.randn(1, 32, 24, 24)
    y = FrequencyBlock(dim=32)(x)
    assert y.shape == x.shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 測 half-precision FFT")
def test_frequency_block_amp_nonpow2_cuda():
    # 迴歸測試：autocast(fp16) + 非 2 次方尺寸，過去會觸發 cuFFT 限制
    blk = FrequencyBlock(dim=48).cuda()
    x = torch.randn(1, 48, 24, 24, device="cuda")
    with torch.autocast("cuda"):
        y = blk(x)
    assert y.shape == x.shape
