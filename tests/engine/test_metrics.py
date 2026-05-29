import torch
from dlcv_hw4.engine.metrics import psnr


def test_psnr_identical_is_high():
    x = torch.rand(2, 3, 16, 16)
    assert psnr(x, x) > 80


def test_psnr_known_value():
    gt = torch.zeros(1, 3, 8, 8)
    pred = torch.full((1, 3, 8, 8), 0.1)
    # MSE=0.01 → PSNR=20log10(1/0.1)=20
    assert abs(psnr(pred, gt) - 20.0) < 0.1
