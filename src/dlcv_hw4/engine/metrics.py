"""PSNR（batch 平均，data_range=max_val）。"""
import torch


def psnr(pred, gt, max_val=1.0):
    mse = torch.mean((pred - gt) ** 2, dim=(1, 2, 3))
    mse = torch.clamp(mse, min=1e-10)
    return (20 * torch.log10(torch.tensor(max_val)) - 10 * torch.log10(mse)).mean().item()
