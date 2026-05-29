import torch
from dlcv_hw4.engine.validate import evaluate


class _IdModel(torch.nn.Module):
    def forward(self, x):
        return {"out": x, "cls_logits": torch.zeros(x.size(0), 2),
                "deg_map": torch.zeros(x.size(0), 1, x.size(2), x.size(3)),
                "photo_ab": torch.zeros(x.size(0), 3, 2)}


def test_evaluate_returns_psnr():
    # degraded==clean → identity 模型 PSNR 很高
    batch = {"degraded": torch.rand(2, 3, 16, 16)}
    batch["clean"] = batch["degraded"].clone()
    loader = [batch]
    score = evaluate(_IdModel(), loader, device="cpu")
    assert score > 80
