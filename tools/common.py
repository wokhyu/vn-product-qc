"""Tiện ích dùng chung cho các script trong tools/."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_cfg(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / "configs" / f"{path.stem}.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def result_dir(name: str) -> Path:
    out = RESULTS / name
    (out / "figures").mkdir(parents=True, exist_ok=True)
    return out


def roboflow_key() -> str | None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("ROBOFLOW_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"') or None
    return os.environ.get("ROBOFLOW_API_KEY")


def class_names(data_yaml: Path) -> list[str]:
    names = yaml.safe_load(open(data_yaml, encoding="utf-8"))["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


def device():
    import torch

    if os.environ.get("QC_DEVICE"):  # vd QC_DEVICE=cpu để không tranh GPU với lúc train
        return os.environ["QC_DEVICE"]
    return 0 if torch.cuda.is_available() else "cpu"
