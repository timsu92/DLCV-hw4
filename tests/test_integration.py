import os
import json
import pytest
import torch

DATA = "data/train"


@pytest.mark.skipif(not os.path.isdir(DATA), reason="需要真實資料")
def test_end_to_end_one_step(tmp_path):
    from dlcv_hw4.data.dataset import PairedRestorationDataset
    from dlcv_hw4.models.promptir import PromptIR
    from dlcv_hw4.losses.losses import CombinedLoss

    stats = {"rain": {"photometric": {"a": 0.85, "b": 20.0},
                      "streak": {"n_dir": [1, 2], "angle_deg": 15, "density": 0.6,
                                 "len_min": 40, "len_max": 120, "width": 5.0,
                                 "opacity": 0.7, "brightness": 240.0,
                                 "len_jitter": 0.2, "bright_jitter": 0.1}},
             "snow": {"photometric": {"a": 1.0, "b": 8.0},
                      "flake": {"density": [0.004, 0.008], "radius_small": [0.8, 2.0],
                                "radius_large": [3.0, 4.0], "large_frac": 0.08,
                                "opacity": 0.5, "brightness": 245.0, "softness": 0.5}}}
    sp = tmp_path / "s.json"
    sp.write_text(json.dumps(stats))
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
