"""還原損失：Charbonnier、FFT、Edge(Sobel)、MS-SSIM 及組合。"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ms_ssim, ssim


def charbonnier(pred, gt, eps=1e-4):
    return torch.sqrt((pred - gt) ** 2 + eps ** 2).mean()


def fft_loss(pred, gt):
    pf = torch.fft.rfft2(pred, norm="ortho")
    gf = torch.fft.rfft2(gt, norm="ortho")
    return (pf.abs() - gf.abs()).abs().mean()


_SOBEL_X = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
_SOBEL_Y = _SOBEL_X.t()


def _sobel(x):
    c = x.size(1)
    kx = _SOBEL_X.to(x.device).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    ky = _SOBEL_Y.to(x.device).view(1, 1, 3, 3).repeat(c, 1, 1, 1)
    gx = F.conv2d(x, kx, padding=1, groups=c)
    gy = F.conv2d(x, ky, padding=1, groups=c)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)


def edge_loss(pred, gt):
    return F.l1_loss(_sobel(pred), _sobel(gt))


def _odd(n):
    n = int(n)
    return n if n % 2 == 1 else n - 1


def msssim_loss(pred, gt):
    """MS-SSIM 損失，對小圖自適應縮小視窗/退回單尺度 SSIM。data_range=1.0。"""
    min_side = min(pred.shape[-2], pred.shape[-1])
    # ms_ssim 預設 5 尺度需 min_side >= (win-1)*16 + 1
    win = 11
    while win > 3 and (win - 1) * 16 + 1 > min_side:
        win -= 2
    if (win - 1) * 16 + 1 <= min_side:
        return 1.0 - ms_ssim(pred, gt, data_range=1.0, win_size=win)
    # 影像太小 → 單尺度 SSIM
    win = max(3, _odd(min(7, min_side)))
    return 1.0 - ssim(pred, gt, data_range=1.0, win_size=win)


def weighted_charbonnier(pred, gt, weather, snow_weight, eps=1e-4):
    """逐樣本 Charbonnier 後按天氣加權平均（雪 ×snow_weight，雨 ×1.0）。

    用「加權平均」而非「加權總和」：保持 loss 尺度穩定（不變動有效 LR），
    同時讓稀疏的雪梯度相對雨提升 snow_weight 倍，抵銷雨的全圖性梯度主宰。
    """
    cb = torch.sqrt((pred - gt) ** 2 + eps ** 2).mean(dim=(1, 2, 3))  # 逐樣本 (B,)
    w = torch.where(weather == 1, torch.full_like(cb, snow_weight),
                    torch.ones_like(cb))
    return (w * cb).sum() / w.sum()


class CombinedLoss(nn.Module):
    """Stage 1：全部損失；Stage 2：只留（加權）Charbonnier（純像素衝 PSNR）。

    snow_weight：雪類別 Charbonnier 加權，抵銷雨的全圖性梯度主宰（見報告 §6）。
    w_photo：光度頭監督，把 photo_ab 錨定在校正目標 (a, b/255)，抑制過度對比校正。
    """

    def __init__(self, w_fft=0.02, w_edge=0.03, w_msssim=0.05, w_cls=0.05,
                 w_degmap=0.05, w_photo=0.0, snow_weight=1.0):
        super().__init__()
        self.w = dict(fft=w_fft, edge=w_edge, msssim=w_msssim, cls=w_cls,
                      degmap=w_degmap, photo=w_photo)
        self.snow_weight = snow_weight
        self.ce = nn.CrossEntropyLoss()

    def forward(self, output, batch, stage):
        pred, gt = output["out"], batch["clean"]
        terms = {"charbonnier": weighted_charbonnier(
            pred, gt, batch["weather"], self.snow_weight)}
        total = terms["charbonnier"]
        if stage == 1:
            terms["fft"] = fft_loss(pred, gt)
            terms["edge"] = edge_loss(pred, gt)
            terms["msssim"] = msssim_loss(pred, gt)
            terms["cls"] = self.ce(output["cls_logits"], batch["weather"])
            mw = batch["map_weight"].view(-1, 1, 1, 1)
            terms["degmap"] = (F.l1_loss(output["deg_map"], batch["deg_map"],
                                         reduction="none") * mw).mean()
            if self.w["photo"] > 0 and "photo_target" in batch:
                tgt = batch["photo_target"]                       # (B,2)
                a_pred, b_pred = output["photo_ab"][..., 0], output["photo_ab"][..., 1]
                terms["photo"] = (F.l1_loss(a_pred, tgt[:, 0:1].expand_as(a_pred))
                                  + F.l1_loss(b_pred, tgt[:, 1:2].expand_as(b_pred)))
            else:
                terms["photo"] = 0.0
            for k in ["fft", "edge", "msssim", "cls", "degmap", "photo"]:
                total = total + self.w[k] * terms[k]
        else:
            for k in ["fft", "edge", "msssim", "cls", "degmap", "photo"]:
                terms[k] = 0.0
        return total, {k: (v.item() if torch.is_tensor(v) else v) for k, v in terms.items()}
