"""YAML config 載入、CLI 點分覆寫、results/<timestamp> run dir。"""
import datetime
import os
import subprocess
import yaml


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _coerce(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    return v


def apply_overrides(cfg, overrides):
    """overrides: ['a.b=1', ...]，就地修改巢狀 dict。"""
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _coerce(val)
    return cfg


def create_run_dir(root, cfg):
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run = os.path.join(root, ts)
    os.makedirs(run, exist_ok=True)
    try:
        cfg = dict(cfg)
        cfg["_git"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"]).decode().strip()
    except Exception:
        pass
    with open(os.path.join(run, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    return run
