import torch
from dlcv_hw4.models.promptir import PromptIR


def test_promptir_forward_outputs():
    model = PromptIR(dim=16, num_blocks=[1, 1, 1, 1], num_refinement=1,
                     heads=[1, 2, 4, 8], prompt_len=5)
    x = torch.rand(1, 3, 64, 64)
    out = model(x)
    assert out["out"].shape == (1, 3, 64, 64)
    assert out["cls_logits"].shape == (1, 2)
    assert out["deg_map"].shape == (1, 1, 64, 64)
    assert out["photo_ab"].shape == (1, 3, 2)
    assert out["out"].min() >= 0 and out["out"].max() <= 1


def test_promptir_backward():
    model = PromptIR(dim=16, num_blocks=[1, 1, 1, 1], num_refinement=1,
                     heads=[1, 2, 4, 8], prompt_len=5)
    out = model(torch.rand(1, 3, 64, 64))
    out["out"].sum().backward()  # 不應拋例外
