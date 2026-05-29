import os
import json
import numpy as np
import pytest
import torch
from PIL import Image

DATA = "data/train"


@pytest.mark.skipif(not os.path.isdir(DATA), reason="需要真實資料")
def test_end_to_end_one_step(tmp_path):
    from dlcv_hw4.data.dataset import PairedRestorationDataset
    from dlcv_hw4.models.promptir import PromptIR
    from dlcv_hw4.losses.losses import CombinedLoss

    stats = {"rain": {"a": [0.84, 0.14], "b": [0.28, 0.13],
                      "streak": {"density": [0.03, 0.08], "length": [8, 20],
                                 "angle_deg": [0, 15], "n_dir": [1, 3], "intensity": [120, 200]}},
             "snow": {"a": [0.89, 0.07], "b": [0.1, 0.07],
                      "flake": {"density": [0.01, 0.03], "radius": [1, 2], "intensity": [200, 255]}}}
    sp = tmp_path / "s.json"; sp.write_text(json.dumps(stats))
    samples = [("rain", "rain-1.png", "rain_clean-1.png", 0)]
    ds = PairedRestorationDataset(f"{DATA}/degraded", f"{DATA}/clean", samples,
                                  str(sp), patch=64, p_synth=0.0, train=True)
    item = ds[0]
    model = PromptIR(dim=16, num_blocks=[1, 1, 1, 1], num_refinement=1, heads=[1, 2, 4, 8])
    crit = CombinedLoss()
    batch = {k: (v[None] if torch.is_tensor(v) else torch.tensor([v])) for k, v in item.items()}
    out = model(batch["degraded"])
    loss, terms = crit(out, batch, stage=1)
    loss.backward()
    assert loss.item() > 0 and out["out"].shape == batch["degraded"].shape
