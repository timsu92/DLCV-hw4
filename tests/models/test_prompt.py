import torch
from dlcv_hw4.models.prompt import PromptBlock


def test_prompt_block_outputs_feature_and_weights():
    x = torch.randn(2, 96, 16, 16)
    pb = PromptBlock(dim=96, prompt_len=5, prompt_size=16, num_heads=4)
    out, weights = pb(x)
    assert out.shape == x.shape
    assert weights.shape == (2, 5)  # 供分類頭/分析


def test_prompt_block_handles_other_resolution():
    x = torch.randn(1, 96, 24, 24)  # 與 prompt_size 不同 → 內部上採樣
    pb = PromptBlock(dim=96, prompt_len=5, prompt_size=16, num_heads=4)
    out, _ = pb(x)
    assert out.shape == x.shape
