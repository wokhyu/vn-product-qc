"""Finetune YOLO từ weight COCO pretrained.

    python tools/train.py --cfg brand                 # các model trong config
    python tools/train.py --cfg brand --model yolov8s  # một model
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime

from ultralytics import YOLO

from common import DATA, RUNS, device, load_cfg, result_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--model", action="append", help="ghi đè danh sách models trong config")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--time", type=float)
    ap.add_argument("--name", help="tên thư mục run (mặc định = tên model)")
    args = ap.parse_args()
    cfg = load_cfg(args.cfg)
    name = cfg["name"]
    data_yaml = DATA / name / "data.yaml"
    assert data_yaml.exists(), "Chạy tools/prepare_split.py trước"
    log = result_dir(name) / "train_log.csv"

    for m in args.model or cfg["models"]:
        run = args.name or m
        best = RUNS / name / run / "weights" / "best.pt"
        if best.exists():
            print(f"{m}: đã có {best}, bỏ qua")
            continue
        kw = dict(data=str(data_yaml), epochs=args.epochs or cfg["epochs"], patience=cfg["patience"],
                  imgsz=cfg["imgsz"], batch=cfg["batch"], seed=cfg["seed"], deterministic=cfg.get("deterministic", False),
                  project=str(RUNS / name), name=run, exist_ok=True, plots=True, device=device(),
                  workers=cfg.get("workers", 2), cache=cfg.get("cache", False))
        t = args.time if args.time is not None else cfg.get("time")
        if t:
            kw["time"] = t
        t0 = time.time()
        YOLO(f"{m}.pt").train(**kw)
        minutes = round((time.time() - t0) / 60, 1)
        new = not log.exists()
        with open(log, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["model", "minutes", "epochs_cfg", "time_cap_h", "batch", "imgsz", "finished_at"])
            w.writerow([run, minutes, kw["epochs"], t, kw["batch"], kw["imgsz"], datetime.now().isoformat(timespec="seconds")])
        print(f"{m}: {minutes} phút")


if __name__ == "__main__":
    main()
