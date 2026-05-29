import torch
from dlcv_hw4.models.degmap import DegradationMapHead


def test_degmap_predicts_map_and_gates():
    head = DegradationMapHead(in_ch=48)
    feat = torch.randn(2, 48, 16, 16)
    deg_map, gated = head(feat)
    assert deg_map.shape == (2, 1, 16, 16)
    assert gated.shape == feat.shape
    assert deg_map.min() >= 0 and deg_map.max() <= 1  # sigmoid
