"""Tải dataset Roboflow (định dạng YOLO) và ghi thẻ dữ liệu.

    python tools/download_roboflow.py --cfg brand
    python tools/download_roboflow.py --cfg defect

Key đọc từ file .env (ROBOFLOW_API_KEY=...). Thử lần lượt các nguồn trong config.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from datetime import datetime, timezone

import yaml
from PIL import Image, ImageDraw, ImageFont

from common import DATA, IMG_EXT, class_names, load_cfg, result_dir, roboflow_key


def try_download(src: dict, version, dest):
    from roboflow import Roboflow

    project = Roboflow(api_key=roboflow_key()).workspace(src["workspace"]).project(src["project"])
    vnums = sorted(int(str(v.version).split("/")[-1]) for v in project.versions())
    if not vnums:
        raise RuntimeError("project không có version nào để tải")
    ver = version or vnums[-1]
    shutil.rmtree(dest, ignore_errors=True)
    project.version(ver).download("yolov11", location=str(dest), overwrite=True)
    info = {k: getattr(project, k, None) for k in ("name", "type", "annotation", "classes", "splits")}
    return ver, vnums, info


def count(dest):
    out = {}
    for sd in sorted(p for p in dest.iterdir() if (p / "images").is_dir()):
        imgs = [p for p in (sd / "images").iterdir() if p.suffix.lower() in IMG_EXT]
        cls = Counter()
        for lab in (sd / "labels").glob("*.txt"):
            for line in lab.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    cls[int(float(line.split()[0]))] += 1
        out[sd.name] = dict(images=len(imgs), boxes=dict(sorted(cls.items())))
    return out


def sample_grid(dest, names, path, n=12, seed=0):
    """Lưới ảnh mẫu có vẽ nhãn gốc để kiểm tra bằng mắt."""
    imgs = sorted(p for sd in dest.iterdir() if (sd / "images").is_dir()
                  for p in (sd / "images").iterdir() if p.suffix.lower() in IMG_EXT)
    random.Random(seed).shuffle(imgs)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    tiles, size = [], 360
    for p in imgs[:n]:
        im = Image.open(p).convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)
        lab = p.parent.parent / "labels" / f"{p.stem}.txt"
        if lab.exists():
            for line in lab.read_text(encoding="utf-8").splitlines():
                v = line.split()
                if len(v) < 5:
                    continue
                c, xy = int(float(v[0])), list(map(float, v[1:]))
                xs, ys = (xy[0::2], xy[1::2]) if len(xy) > 4 else (None, None)
                if xs:
                    x0, y0, x1, y1 = min(xs) * W, min(ys) * H, max(xs) * W, max(ys) * H
                else:
                    xc, yc, w, h = xy
                    x0, y0, x1, y1 = (xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H
                d.rectangle([x0, y0, x1, y1], outline=(27, 175, 122), width=max(2, W // 200))
                d.text((x0 + 3, y0 + 3), names[c] if c < len(names) else str(c), fill=(255, 255, 0), font=font)
        im.thumbnail((size, size))
        tiles.append(im)
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    grid = Image.new("RGB", (cols * size, rows * size), "white")
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % cols) * size, (i // cols) * size))
    grid.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    args = ap.parse_args()
    cfg = load_cfg(args.cfg)
    assert roboflow_key(), "Chưa có ROBOFLOW_API_KEY trong .env"
    dest = DATA / "raw" / cfg["name"]
    errors = []
    for src in cfg["sources"]:
        try:
            ver, vnums, info = try_download(src, cfg.get("version"), dest)
            break
        except Exception as e:  # thử nguồn dự phòng
            errors.append(f"{src['workspace']}/{src['project']}: {e}")
            print("Lỗi:", errors[-1])
    else:
        raise SystemExit("Không tải được nguồn nào:\n" + "\n".join(errors))

    meta = yaml.safe_load(open(dest / "data.yaml", encoding="utf-8"))
    names = class_names(dest / "data.yaml")
    card = dict(
        name=cfg["name"], workspace=src["workspace"], project=src["project"], version=ver, versions=vnums,
        url=f"https://universe.roboflow.com/{src['workspace']}/{src['project']}/dataset/{ver}",
        license=(meta.get("roboflow") or {}).get("license"), classes=names, splits=count(dest),
        project_info=info, failed_sources=errors, downloaded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    out = result_dir(cfg["name"])
    json.dump(card, open(out / "data_card.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=str)
    sample_grid(dest, names, out / "figures" / "samples_raw.jpg")
    print(json.dumps({k: card[k] for k in ("workspace", "project", "version", "license", "classes", "splits")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
