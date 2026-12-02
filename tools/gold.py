"""Gold test: nhóm gán nhãn lại thủ công một tập con của test.

1) Xuất ảnh cho nhóm gán nhãn (không kèm nhãn gốc):
    python tools/gold.py export --cfg brand --n 100
   Tạo gold/brand/to_label/g001.jpg ... và gold/brand/to_label.zip, classes.txt, mapping.csv.

2) Nhóm upload zip lên Roboflow (project mới, cùng tên lớp trong classes.txt), gán nhãn,
   export dạng YOLOv11 KHÔNG resize/letterbox, giải nén vào gold/brand/labeled/.

3) Nhập nhãn của nhóm và so với nhãn gốc:
    python tools/gold.py import --cfg brand
   Tạo data/gold_brand/ (để evaluate.py --gold) và results/brand/label_agreement.json.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from common import DATA, IMG_EXT, ROOT, class_names, load_cfg, result_dir

GOLD = ROOT / "gold"
GID = re.compile(r"^(g\d{3})", re.I)


def read_labels(path: Path):
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            v = line.split()
            if len(v) < 5:
                continue
            c, xy = int(float(v[0])), list(map(float, v[1:]))
            if len(xy) > 4:  # polygon -> bbox
                xs, ys = xy[0::2], xy[1::2]
                xy = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)]
            rows.append((c, *xy))
    return rows


def export(cfg, n, seed):
    name = cfg["name"]
    test = DATA / name / "test"
    names = class_names(DATA / name / "data.yaml")
    imgs = sorted((test / "images").iterdir())
    by_cls = defaultdict(list)
    for p in imgs:
        cls = {r[0] for r in read_labels(test / "labels" / f"{p.stem}.txt")}
        by_cls[min(cls) if cls else -1].append(p)
    rng = np.random.default_rng(seed)
    for v in by_cls.values():
        rng.shuffle(v)
    chosen = []
    while len(chosen) < min(n, len(imgs)):  # lấy xoay vòng theo lớp để tập con cân bằng
        for k in sorted(by_cls):
            if by_cls[k] and len(chosen) < n:
                chosen.append(by_cls[k].pop())
    out = GOLD / name / "to_label"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    rows = []
    for i, p in enumerate(chosen, 1):
        gid = f"g{i:03d}"
        shutil.copy2(p, out / f"{gid}{p.suffix.lower()}")
        rows.append(dict(gold_id=gid, test_image=p.name))
    pd.DataFrame(rows).to_csv(GOLD / name / "mapping.csv", index=False)
    (GOLD / name / "classes.txt").write_text("\n".join(names), encoding="utf-8")
    shutil.make_archive(str(GOLD / name / "to_label"), "zip", out)
    print(f"Đã xuất {len(rows)} ảnh: {GOLD / name / 'to_label.zip'}")
    print("Tên lớp cần tạo trên Roboflow:", names)


def iou(a, b):
    ax0, ay0, ax1, ay1 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx0, by0, bx1, by1 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / max(a[3] * a[4] + b[3] * b[4] - inter, 1e-9)


def match(gold, orig, thr=0.5):
    pairs = sorted(((iou(g, o), i, j) for i, g in enumerate(gold) for j, o in enumerate(orig)), reverse=True)
    ug, uo, out = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i in ug or j in uo:
            continue
        ug.add(i)
        uo.add(j)
        out.append((i, j, v))
    return out


def import_(cfg, member_col):
    name = cfg["name"]
    names = class_names(DATA / name / "data.yaml")
    lower = {n.strip().lower(): i for i, n in enumerate(names)}
    src = GOLD / name / "labeled"
    yml = next(src.rglob("data.yaml"), None)
    assert yml, f"Không thấy data.yaml trong {src}. Giải nén export YOLO của Roboflow vào đây."
    gnames = class_names(yml)
    remap = {}
    for i, n in enumerate(gnames):
        assert n.strip().lower() in lower, f"Lớp '{n}' của nhóm không có trong model: {names}"
        remap[i] = lower[n.strip().lower()]
    mapping = pd.read_csv(GOLD / name / "mapping.csv").set_index("gold_id").test_image.to_dict()

    dst = DATA / f"gold_{name}" / "test"
    shutil.rmtree(dst.parent, ignore_errors=True)
    (dst / "images").mkdir(parents=True)
    (dst / "labels").mkdir(parents=True)
    test = DATA / name / "test"
    per_img, seen = [], set()
    for img in sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT):
        m = GID.match(img.name)
        if not m or m.group(1).lower() in seen:
            continue
        gid = m.group(1).lower()
        seen.add(gid)
        gl = [(remap[r[0]], *r[1:]) for r in read_labels(img.parent.parent / "labels" / f"{img.stem}.txt")]
        shutil.copy2(img, dst / "images" / f"{gid}{img.suffix.lower()}")
        (dst / "labels" / f"{gid}.txt").write_text(
            "\n".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in gl), encoding="utf-8")
        orig_img = test / "images" / mapping[gid]
        ol = read_labels(test / "labels" / f"{Path(mapping[gid]).stem}.txt")
        with Image.open(img) as a, Image.open(orig_img) as b:
            same_aspect = abs(a.size[0] / a.size[1] - b.size[0] / b.size[1]) < 0.01
        mt = match(gl, ol) if same_aspect else []
        per_img.append(dict(gold_id=gid, test_image=mapping[gid], same_aspect=same_aspect, gold_boxes=len(gl),
                            orig_boxes=len(ol), matched=len(mt),
                            class_agree=sum(gl[i][0] == ol[j][0] for i, j, _ in mt),
                            mean_iou=float(np.mean([v for *_, v in mt])) if mt else np.nan))
    yaml.safe_dump(dict(path=str(dst.parent), train="test/images", val="test/images", test="test/images",
                        names={i: n for i, n in enumerate(names)}),
                   open(dst.parent / "data.yaml", "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
    df = pd.DataFrame(per_img)
    out = result_dir(name)
    df.to_csv(out / "label_agreement_per_image.csv", index=False)
    ok = df[df.same_aspect]
    summ = dict(images=len(df), images_compared=len(ok), gold_boxes=int(df.gold_boxes.sum()),
                orig_boxes=int(ok.orig_boxes.sum()), matched_iou50=int(ok.matched.sum()),
                class_agree=int(ok.class_agree.sum()),
                class_agree_rate=float(ok.class_agree.sum() / max(ok.matched.sum(), 1)),
                mean_iou_matched=float(np.nanmean(ok.mean_iou)) if len(ok) else None,
                gold_only_boxes=int((ok.gold_boxes - ok.matched).sum()),
                orig_only_boxes=int((ok.orig_boxes - ok.matched).sum()),
                images_identical=int(((ok.gold_boxes == ok.matched) & (ok.orig_boxes == ok.matched)
                                      & (ok.class_agree == ok.matched)).sum()))
    json.dump(summ, open(out / "label_agreement.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(summ, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "import"])
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_cfg(args.cfg)
    export(cfg, args.n, args.seed) if args.action == "export" else import_(cfg, None)


if __name__ == "__main__":
    main()
