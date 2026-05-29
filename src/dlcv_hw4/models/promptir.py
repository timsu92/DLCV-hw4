"""PromptIR 主體：4 層 UNet + prompt blocks + 頻率/光度/退化圖改良。"""
import torch
import torch.nn as nn
from .layers import TransformerBlock, Downsample, Upsample
from .frequency import FrequencyBlock
from .prompt import PromptBlock
from .photometric import PhotometricHead
from .degmap import DegradationMapHead


def _seq(dim, n, heads):
    return nn.Sequential(*[TransformerBlock(dim, heads) for _ in range(n)])


class PromptIR(nn.Module):
    def __init__(self, dim=48, num_blocks=(4, 6, 6, 8), num_refinement=4,
                 heads=(1, 2, 4, 8), prompt_len=5, use_freq=True,
                 use_photometric=True, use_degmap=True):
        super().__init__()
        self.use_freq = use_freq
        self.use_photometric = use_photometric
        self.use_degmap = use_degmap

        self.photo = PhotometricHead(3) if use_photometric else None
        self.patch_embed = nn.Conv2d(3, dim, 3, padding=1, bias=False)

        # Encoder
        self.enc1 = _seq(dim, num_blocks[0], heads[0])
        self.down1 = Downsample(dim)
        self.enc2 = _seq(dim * 2, num_blocks[1], heads[1])
        self.down2 = Downsample(dim * 2)
        self.enc3 = _seq(dim * 4, num_blocks[2], heads[2])
        self.down3 = Downsample(dim * 4)
        self.latent = _seq(dim * 8, num_blocks[3], heads[3])
        self.freq = FrequencyBlock(dim * 8) if use_freq else None

        # Decoder（含 prompt block，介於每兩層之間）
        self.prompt3 = PromptBlock(dim * 4, prompt_len, 16, heads[2])
        self.up3 = Upsample(dim * 8)
        self.reduce3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=False)
        self.dec3 = _seq(dim * 4, num_blocks[2], heads[2])

        self.prompt2 = PromptBlock(dim * 2, prompt_len, 32, heads[1])
        self.up2 = Upsample(dim * 4)
        self.reduce2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=False)
        self.dec2 = _seq(dim * 2, num_blocks[1], heads[1])

        self.prompt1 = PromptBlock(dim, prompt_len, 64, heads[0])
        self.up1 = Upsample(dim * 2)
        self.dec1 = _seq(dim * 2, num_blocks[0], heads[0])

        self.refine = _seq(dim * 2, num_refinement, heads[0])
        self.degmap = DegradationMapHead(dim * 2) if use_degmap else None
        self.output = nn.Conv2d(dim * 2, 3, 3, padding=1, bias=False)

        # prompt 雨/雪分類頭（吃三層 prompt-weights 串接）
        self.classifier = nn.Linear(prompt_len * 3, 2)

    def forward(self, x):
        inp = x
        photo_ab = torch.zeros(x.size(0), 3, 2, device=x.device)
        if self.photo is not None:
            x, photo_ab = self.photo(x)

        f1 = self.enc1(self.patch_embed(x))
        f2 = self.enc2(self.down1(f1))
        f3 = self.enc3(self.down2(f2))
        lat = self.latent(self.down3(f3))
        if self.freq is not None:
            lat = self.freq(lat)

        p3, w3 = self.prompt3(f3)
        d3 = self.reduce3(torch.cat([self.up3(lat), p3], 1))
        d3 = self.dec3(d3)

        p2, w2 = self.prompt2(f2)
        d2 = self.reduce2(torch.cat([self.up2(d3), p2], 1))
        d2 = self.dec2(d2)

        p1, w1 = self.prompt1(f1)
        d1 = torch.cat([self.up1(d2), p1], 1)
        d1 = self.dec1(d1)

        r = self.refine(d1)
        if self.degmap is not None:
            deg_map, r = self.degmap(r)
        else:
            deg_map = torch.zeros(x.size(0), 1, x.size(2), x.size(3), device=x.device)

        out = torch.clamp(self.output(r) + inp, 0.0, 1.0)  # 全域殘差
        cls_logits = self.classifier(torch.cat([w1, w2, w3], dim=1))
        return {"out": out, "cls_logits": cls_logits, "deg_map": deg_map, "photo_ab": photo_ab}
