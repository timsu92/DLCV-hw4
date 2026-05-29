"""翻轉 TTA（4 view）與多模型 ensemble。"""
import torch


_FLIPS = [(), (-1,), (-2,), (-1, -2)]  # 原圖、水平、垂直、水平+垂直


@torch.no_grad()
def tta_forward(model, x):
    acc = torch.zeros_like(x)
    for dims in _FLIPS:
        xi = torch.flip(x, dims) if dims else x
        yi = model(xi)["out"]
        yi = torch.flip(yi, dims) if dims else yi
        acc += yi
    return acc / len(_FLIPS)


@torch.no_grad()
def ensemble_forward(models, x, tta=True):
    acc = torch.zeros_like(x)
    for m in models:
        acc += tta_forward(m, x) if tta else m(x)["out"]
    return acc / len(models)
