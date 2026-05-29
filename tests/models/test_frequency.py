import torch
from dlcv_hw4.models.frequency import FrequencyBlock


def test_frequency_block_shape_and_grad():
    x = torch.randn(2, 48, 16, 16, requires_grad=True)
    blk = FrequencyBlock(dim=48)
    y = blk(x)
    assert y.shape == x.shape
    y.sum().backward()
    assert x.grad is not None
