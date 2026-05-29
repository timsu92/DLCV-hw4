import torch
from dlcv_hw4.losses.losses import charbonnier, fft_loss, edge_loss, msssim_loss


def test_charbonnier_zero_for_identical():
    x = torch.rand(2, 3, 16, 16)
    assert charbonnier(x, x).item() < 1e-3


def test_losses_positive_for_different():
    a = torch.rand(2, 3, 16, 16)
    b = torch.rand(2, 3, 16, 16)
    assert fft_loss(a, b).item() > 0
    assert edge_loss(a, b).item() > 0
    val = msssim_loss(a, b).item()
    assert 0 <= val < 2


def test_msssim_works_on_large_patch():
    # 訓練 patch 可能 128px，確保不因尺度限制報錯
    a = torch.rand(1, 3, 128, 128)
    b = torch.rand(1, 3, 128, 128)
    assert msssim_loss(a, b).item() >= 0
