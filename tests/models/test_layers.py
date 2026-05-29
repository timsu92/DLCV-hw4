import torch
from dlcv_hw4.models.layers import (
    LayerNorm, MDTA, GDFN, TransformerBlock, Downsample, Upsample)


def test_transformer_block_preserves_shape():
    x = torch.randn(2, 48, 16, 16)
    blk = TransformerBlock(dim=48, num_heads=2, ffn_expansion=2.66)
    y = blk(x)
    assert y.shape == x.shape


def test_mdta_and_gdfn_shapes():
    x = torch.randn(2, 32, 8, 8)
    assert MDTA(32, num_heads=4)(x).shape == x.shape
    assert GDFN(32, ffn_expansion=2.0)(x).shape == x.shape
    assert LayerNorm(32)(x).shape == x.shape


def test_down_up_sample():
    x = torch.randn(2, 48, 16, 16)
    d = Downsample(48)(x)
    assert d.shape == (2, 96, 8, 8)
    u = Upsample(96)(d)
    assert u.shape == (2, 48, 16, 16)
