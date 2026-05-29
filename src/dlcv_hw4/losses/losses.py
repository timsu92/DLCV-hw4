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


class CombinedLoss(nn.Module):
    """Stage 1：全部損失；Stage 2：只留 Charbonnier（純像素衝 PSNR）。"""

    def __init__(self, w_fft=0.02, w_edge=0.03, w_msssim=0.05, w_cls=0.05, w_degmap=0.05):
        super().__init__()
        self.w = dict(fft=w_fft, edge=w_edge, msssim=w_msssim, cls=w_cls, degmap=w_degmap)
        self.ce = nn.CrossEntropyLoss()

    def forward(self, output, batch, stage):
        pred, gt = output["out"], batch["clean"]
        terms = {"charbonnier": charbonnier(pred, gt)}
        total = terms["charbonnier"]
        if stage == 1:
            terms["fft"] = fft_loss(pred, gt)
            terms["edge"] = edge_loss(pred, gt)
            terms["msssim"] = msssim_loss(pred, gt)
            terms["cls"] = self.ce(output["cls_logits"], batch["weather"])
            mw = batch["map_weight"].view(-1, 1, 1, 1)
            terms["degmap"] = (F.l1_loss(output["deg_map"], batch["deg_map"],
                                         reduction="none") * mw).mean()
            for k in ["fft", "edge", "msssim", "cls", "degmap"]:
                total = total + self.w[k] * terms[k]
        else:
            for k in ["fft", "edge", "msssim", "cls", "degmap"]:
                terms[k] = 0.0
        return total, {k: (v.item() if torch.is_tensor(v) else v) for k, v in terms.items()}
