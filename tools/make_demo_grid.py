"""Chạy pipeline trên vài ảnh test và ghép thành hình cho báo cáo / slide.

    python tools/make_demo_grid.py
"""
from __future__ import annotations

import random

import cv2
import numpy as np

from common import DATA, RESULTS, ROOT
from pipeline import QCPipeline


def first_with(name, cls_id, rng, exclude=()):
    imgs = sorted((DATA / name / "test" / "images").iterdir())
    rng.shuffle(imgs)
    for p in imgs:
        lab = DATA / name / "test" / "labels" / f"{p.stem}.txt"
        ids = {int(l.split()[0]) for l in lab.read_text().splitlines() if l.strip()} if lab.exists() else set()
        if cls_id in ids and p not in exclude:
            return p
    return None


def tile(im, size=420):
    h, w = im.shape[:2]
    s = size / max(h, w)
    im = cv2.resize(im, (int(w * s), int(h * s)))
    out = np.full((size, size, 3), 255, np.uint8)
    y, x = (size - im.shape[0]) // 2, (size - im.shape[1]) // 2
    out[y:y + im.shape[0], x:x + im.shape[1]] = im
    return out


def main():
    rng = random.Random(3)
    pipe = QCPipeline()
    names = pipe.product_names
    expected = "Sting cans"
    row1 = [first_with("brand", names.index(expected), rng), first_with("brand", names.index("Redbull cans"), rng),
            first_with("brand", names.index("Vinamilk 1l box"), rng)]
    dn = ["bottle", "losse_cap", "miss_label", "no_cap", "underfilled"]
    row2 = [first_with("defect", dn.index(c), rng) for c in ("bottle", "no_cap", "underfilled")]
    tiles, log = [], []
    for paths, exp in [(row1, expected), (row2, None)]:
        row = []
        for p in paths:
            im = cv2.imread(str(p))
            res = pipe.run(im, exp)
            row.append(tile(pipe.draw(im, res)))
            log.append(f"{p.name}\t{exp}\t{res.status}\t{'; '.join(res.reasons)}")
        tiles.append(np.hstack(row))
    grid = np.vstack(tiles)
    for out in (RESULTS / "demo_grid.jpg", ROOT / "report" / "figures" / "demo_grid.jpg"):
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (RESULTS / "demo_grid.tsv").write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
