import torch
from dlcv_hw4.engine.inference import tta_forward, ensemble_forward


class _IdModel(torch.nn.Module):
    def forward(self, x):
        return {"out": x}


def test_tta_identity_preserved():
    x = torch.rand(1, 3, 16, 16)
    out = tta_forward(_IdModel(), x)
    assert out.shape == x.shape
    assert torch.allclose(out, x, atol=1e-5)  # identity 經翻轉平均仍還原


def test_ensemble_averages():
    x = torch.rand(1, 3, 16, 16)
    out = ensemble_forward([_IdModel(), _IdModel()], x, tta=False)
    assert torch.allclose(out, x, atol=1e-5)
