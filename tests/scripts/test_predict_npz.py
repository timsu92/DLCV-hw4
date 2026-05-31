import numpy as np
import torch
from PIL import Image
from dlcv_hw4.scripts.predict_npz import restore_to_npz


class _IdModel(torch.nn.Module):
    def forward(self, x):
        return {"out": x}


def test_npz_format(tmp_path):
    test_dir = tmp_path / "test"
    test_dir.mkdir()
    for name in ["0.png", "1.png"]:
        Image.fromarray(np.random.randint(0, 255, (32, 32, 3), np.uint8)).save(test_dir / name)
    out = tmp_path / "pred.npz"
    restore_to_npz(_IdModel(), str(test_dir), str(out), device="cpu", tta=False)
    data = np.load(out)
    assert set(data.files) == {"0.png", "1.png"}
    assert data["0.png"].shape == (3, 32, 32)
    assert data["0.png"].dtype == np.uint8
