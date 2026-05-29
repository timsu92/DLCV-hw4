import torch
from dlcv_hw4.models.photometric import PhotometricHead


def test_photometric_corrects_and_reports_ab():
    head = PhotometricHead(in_ch=3)
    x = torch.rand(2, 3, 16, 16)
    corrected, ab = head(x)
    assert corrected.shape == x.shape
    assert ab.shape == (2, 3, 2)  # per-channel (a,b)
