"""訓練核心：單一 stage 迴圈，含 warmup→cosine、AMP、EMA、梯度累積。

多卡由進入點以 DDP 包裝後傳入；EMA 對未包裝的核心模型更新（ema_src）。
分散式時傳入 DistributedSampler，每 epoch set_epoch 以正確 shuffle。
"""
import copy
import math
import torch


def _lr_at(it, total, warmup, base_lr, min_lr):
    if warmup > 0 and it < warmup:
        return base_lr * (it + 1) / warmup
    prog = (it - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * prog))


class EMA:
    """指數移動平均權重；shadow 為一份獨立、不需梯度的模型副本。"""

    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)


def train_one_stage(model, loader, criterion, optimizer, device, epochs,
                    loss_stage, warmup_iters, min_lr, base_lr, amp=True,
                    ema=None, accum_steps=1, ema_src=None, sampler=None,
                    return_losses=False, val_every=0, val_hook=None,
                    ckpt_every=0, ckpt_hook=None):
    """訓練單一 stage。

    val_every>0 且提供 val_hook 時，每 val_every epoch（及最後一 epoch）呼叫
    val_hook(epoch) 做 stage 內驗證；val_hook 須在所有 rank 上一致呼叫並自行處理
    rank0 工作與 barrier（見 scripts/train.py）。
    ckpt_every>0 且提供 ckpt_hook 時，每 ckpt_every epoch 輕量存檔（純 EMA，不含驗證）。
    回傳每 epoch 的診斷 dict（逐項損失均值 + grad_norm）。
    """
    model.train()
    try:
        model.to(device)
    except Exception:
        pass
    ema_src = ema_src if ema_src is not None else model
    use_amp = amp and str(device) != "cpu"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total_iters = epochs * len(loader)
    it = 0
    epoch_log = []

    def _step():
        scaler.unscale_(optimizer)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1e9).item()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update(ema_src)
        return gn

    for epoch in range(epochs):
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        term_sums = {}
        grad_norms = []
        step = -1
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader):
            lr = _lr_at(it, total_iters, warmup_iters, base_lr, min_lr)
            for g in optimizer.param_groups:
                g["lr"] = lr
            batch = {k: (v.to(device) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            with torch.autocast(device_type="cuda" if str(device) != "cpu" else "cpu",
                                enabled=use_amp):
                out = model(batch["degraded"])
                loss, terms = criterion(out, batch, stage=loss_stage)
            scaler.scale(loss / accum_steps).backward()
            if (step + 1) % accum_steps == 0:
                grad_norms.append(_step())
            for k, v in terms.items():
                term_sums[k] = term_sums.get(k, 0.0) + float(v)
            term_sums["total"] = term_sums.get("total", 0.0) + loss.item()
            it += 1
        # flush 殘餘累積梯度（當 len(loader) 非 accum_steps 整數倍時，避免丟梯度）
        if step >= 0 and (step + 1) % accum_steps != 0:
            grad_norms.append(_step())
        n = len(loader)
        rec = {k: v / n for k, v in term_sums.items()}
        rec["grad_norm"] = sum(grad_norms) / max(len(grad_norms), 1)
        epoch_log.append(rec)
        if ckpt_hook is not None and ckpt_every and (epoch + 1) % ckpt_every == 0:
            ckpt_hook(epoch + 1)
        if val_hook is not None and val_every and (
                (epoch + 1) % val_every == 0 or epoch + 1 == epochs):
            val_hook(epoch + 1)
            model.train()
    return epoch_log if return_losses else None
