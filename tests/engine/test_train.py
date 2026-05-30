import torch
from torch.utils.data import DataLoader
from dlcv_hw4.engine.train import train_one_stage
from dlcv_hw4.losses.losses import CombinedLoss


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Conv2d(3, 3, 3, padding=1)

    def forward(self, x):
        return {"out": torch.clamp(self.net(x), 0, 1),
                "cls_logits": torch.zeros(x.size(0), 2),
                "deg_map": torch.zeros(x.size(0), 1, x.size(2), x.size(3)),
                "photo_ab": torch.zeros(x.size(0), 3, 2)}


def _loader():
    deg = torch.rand(4, 3, 16, 16)
    clean = deg.clone()
    items = [{"degraded": deg[i], "clean": clean[i], "weather": 0,
              "deg_map": torch.zeros(1, 16, 16), "map_weight": 1.0} for i in range(4)]

    def collate(b):
        return {"degraded": torch.stack([x["degraded"] for x in b]),
                "clean": torch.stack([x["clean"] for x in b]),
                "weather": torch.tensor([x["weather"] for x in b]),
                "deg_map": torch.stack([x["deg_map"] for x in b]),
                "map_weight": torch.tensor([x["map_weight"] for x in b])}
    return DataLoader(items, batch_size=4, collate_fn=collate)


def test_train_one_stage_reduces_loss():
    model = _TinyModel()
    crit = CombinedLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = train_one_stage(model, _loader(), crit, opt, device="cpu",
                             epochs=3, loss_stage=2, warmup_iters=2,
                             min_lr=1e-6, base_lr=1e-3, amp=False, return_losses=True)
    # train_one_stage 現回傳逐 epoch 診斷 dict（含逐項損失 + grad_norm）
    assert losses[-1]["total"] < losses[0]["total"]
    assert "grad_norm" in losses[-1]
