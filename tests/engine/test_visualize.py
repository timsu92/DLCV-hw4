import json
import numpy as np
import torch
from dlcv_hw4.engine.visualize import (
    plot_training_curve, plot_confusion_matrix, save_restoration_grid)
from dlcv_hw4.engine.validate import collect_cls_predictions


def test_plot_training_curve(tmp_path):
    history = {"stages": [{"stage": 0, "epoch_losses": [1.0, 0.5, 0.3], "val_psnr": 28.1},
                          {"stage": 1, "epoch_losses": [0.3, 0.25], "val_psnr": 31.2}]}
    out = tmp_path / "curve.png"
    plot_training_curve(history, str(out))
    assert out.exists() and out.stat().st_size > 0


def test_plot_confusion_matrix(tmp_path):
    out = tmp_path / "cm.png"
    cm = plot_confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1], ["rain", "snow"], str(out))
    assert out.exists()
    assert cm.shape == (2, 2)
    assert cm[0, 0] == 1 and cm[1, 1] == 2


def test_save_restoration_grid(tmp_path):
    deg = torch.rand(3, 32, 32); res = torch.rand(3, 32, 32); cln = torch.rand(3, 32, 32)
    out = tmp_path / "grid.png"
    save_restoration_grid([(deg, res, cln)], str(out))
    assert out.exists()


class _ClsModel(torch.nn.Module):
    def forward(self, x):
        b = x.size(0)
        return {"out": x, "cls_logits": torch.tensor([[2.0, 0.0]] * b),
                "deg_map": torch.zeros(b, 1, x.size(2), x.size(3)),
                "photo_ab": torch.zeros(b, 3, 2)}


def test_collect_cls_predictions():
    batch = {"degraded": torch.rand(2, 3, 16, 16), "weather": torch.tensor([0, 1])}
    yt, yp = collect_cls_predictions(_ClsModel(), [batch], device="cpu")
    assert yt == [0, 1] and yp == [0, 0]  # 模型恆預測類 0
