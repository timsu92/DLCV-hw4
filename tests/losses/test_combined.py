import torch
from dlcv_hw4.losses.losses import CombinedLoss


def _fake_batch(map_weight=1.0):
    return {
        "clean": torch.rand(2, 3, 16, 16),
        "weather": torch.tensor([0, 1]),
        "deg_map": torch.rand(2, 1, 16, 16),
        "map_weight": torch.tensor([map_weight, map_weight]),
    }


def _fake_output(batch):
    return {
        "out": batch["clean"] + 0.1 * torch.randn_like(batch["clean"]),
        "cls_logits": torch.randn(2, 2),
        "deg_map": torch.rand(2, 1, 16, 16),
        "photo_ab": torch.zeros(2, 3, 2),
    }


def test_stage1_uses_all_terms():
    crit = CombinedLoss(w_fft=0.02, w_edge=0.03, w_msssim=0.05, w_cls=0.05, w_degmap=0.05)
    batch = _fake_batch()
    total, terms = crit(_fake_output(batch), batch, stage=1)
    for k in ["charbonnier", "fft", "edge", "msssim", "cls", "degmap"]:
        assert k in terms
    assert total.item() > 0


def test_stage2_only_charbonnier():
    crit = CombinedLoss(w_fft=0.02, w_edge=0.03, w_msssim=0.05, w_cls=0.05, w_degmap=0.05)
    batch = _fake_batch()
    total, terms = crit(_fake_output(batch), batch, stage=2)
    assert terms["fft"] == 0.0
    assert terms["msssim"] == 0.0
    assert terms["cls"] == 0.0
