from dlcv_hw4.engine.config import load_config, apply_overrides, create_run_dir


def test_override_nested_key(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("train:\n  lr: 0.0002\n  batch: 8\n")
    cfg = load_config(str(cfg_file))
    cfg = apply_overrides(cfg, ["train.lr=0.001", "train.batch=4"])
    assert cfg["train"]["lr"] == 0.001
    assert cfg["train"]["batch"] == 4


def test_create_run_dir_writes_config(tmp_path):
    run = create_run_dir(str(tmp_path), {"a": 1})
    import os
    assert os.path.exists(os.path.join(run, "config.yaml"))
