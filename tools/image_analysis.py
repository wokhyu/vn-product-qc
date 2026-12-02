"""Đánh giá theo khía cạnh ảnh.

    python tools/image_analysis.py --cfg brand
    python tools/image_analysis.py --cfg defect

Gồm 4 phần, mỗi phần ghi vào results/<name>/:
  stats   đặc điểm ảnh (độ sáng, tương phản, độ nét, kích thước vật thể), so train với test
  cond    Recall theo nhóm điều kiện ảnh (tối/sáng, mờ/nét, vật nhỏ/lớn)
  robust  độ bền khi biến đổi ảnh test (thiếu sáng, chói, mờ, mờ chuyển động, nhiễu, JPEG, độ phân giải thấp)
  errors  ảnh bỏ sót và báo nhầm, vẽ nhãn thật (xanh) và dự đoán (cam)

predict và val chạy ở hai process khác nhau (val rồi predict trong cùng process bị segfault trên Windows).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFont

from common import DATA, IMG_EXT, RUNS, class_names, device, load_cfg, result_dir
from qc_utils import wilson_interval

VI = {"losse_cap": "nắp lỏng", "no_cap": "mất nắp", "underfilled": "thiếu nước", "miss_label": "thiếu nhãn", "bottle": "chai"}
BLUE, ORANGE, GREEN, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"

# ---------- Biến đổi ảnh cho kiểm tra độ bền ----------


def _gamma(im, g):
    lut = (255 * (np.arange(256) / 255) ** g).clip(0, 255).astype(np.uint8)
    return cv2.LUT(im, lut)


def _motion(im, k=15):
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1 / k
    return cv2.filter2D(im, -1, ker)


def _noise(im, sigma=20, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(im.astype(np.float32) + rng.normal(0, sigma, im.shape), 0, 255).astype(np.uint8)


def _jpeg(im, q=10):
    ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _lowres(im, f=0.25):
    h, w = im.shape[:2]
    small = cv2.resize(im, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


PERTURB = {
    "goc": ("Ảnh gốc", lambda im: im),
    "toi": ("Thiếu sáng (gamma 2,5)", lambda im: _gamma(im, 2.5)),
    "choi": ("Chói (gamma 0,4)", lambda im: _gamma(im, 0.4)),
    "mo": ("Mờ Gaussian (sigma 3)", lambda im: cv2.GaussianBlur(im, (0, 0), 3)),
    "chuyendong": ("Mờ chuyển động (15 px)", _motion),
    "nhieu": ("Nhiễu Gaussian (sigma 20)", _noise),
    "jpeg": ("Nén JPEG (chất lượng 10)", _jpeg),
    "phangiai": ("Độ phân giải 1/4", _lowres),
}

# ---------- Tiện ích ----------


def best_weights(name):
    summ = json.load(open(result_dir(name) / "summary.json", encoding="utf-8"))
    return RUNS / name / summ["best_model"] / "weights" / "best.pt", summ


def read_gt(lab: Path):
    out = []
    if lab.exists():
        for line in lab.read_text(encoding="utf-8").splitlines():
            v = line.split()
            if len(v) == 5:
                out.append((int(v[0]), *map(float, v[1:])))
    return out


def xywhn_to_xyxy(b, w, h):
    _, xc, yc, bw, bh = b
    return np.array([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def image_features(path):
    im = cv2.imread(str(path))
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    # Bỏ viền đen do letterbox của Roboflow khi tính đặc trưng
    mask = gray > 3
    if mask.mean() < 0.2:
        mask = np.ones_like(gray, bool)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return dict(brightness=float(hsv[..., 2][mask].mean()), contrast=float(gray[mask].std()),
                sharpness=float(np.log10(lap[mask].var() + 1)), saturation=float(hsv[..., 1][mask].mean()))


def font(size=16):
    for f in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


# ---------- 1. Đặc điểm ảnh ----------


def part_stats(name, out):
    rows = []
    for split, cap in (("train", 600), ("test", None)):
        imgs = sorted((DATA / name / split / "images").iterdir())
        if cap and len(imgs) > cap:
            imgs = [imgs[i] for i in np.linspace(0, len(imgs) - 1, cap).astype(int)]
        for p in imgs:
            f = image_features(p)
            gts = read_gt(DATA / name / split / "labels" / f"{p.stem}.txt")
            f.update(split=split, image=p.name, n_boxes=len(gts),
                     box_area=float(np.median([b[3] * b[4] for b in gts])) if gts else np.nan)
            rows.append(f)
    df = pd.DataFrame(rows)
    df.to_csv(out / "image_stats.csv", index=False)
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    spec = [("brightness", "Độ sáng (trung bình kênh V, 0-255)"), ("contrast", "Độ tương phản (độ lệch chuẩn mức xám)"),
            ("sharpness", "Độ nét (log10 phương sai Laplacian)"), ("box_area", "Diện tích hộp / diện tích ảnh")]
    for a, (col, title) in zip(ax, spec):
        for split, color in (("train", BLUE), ("test", ORANGE)):
            v = df[df.split == split][col].dropna()
            a.hist(v, bins=25, histtype="step", lw=2, color=color, density=True, label=split)
        a.set_title(title, fontsize=10)
        a.set_yticks([])
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "image_stats.png", dpi=150)
    plt.close(fig)
    summ = df.groupby("split")[["brightness", "contrast", "sharpness", "saturation", "box_area"]].median().round(3)
    summ.to_csv(out / "image_stats_summary.csv")
    print(summ)


# ---------- 2 + 4. Dự đoán trên test: theo điều kiện ảnh và ảnh lỗi ----------


def predict_test(model, name, img_dir, lab_dir, defect_ids, conf_keep=0.001):
    recs = []
    paths = [str(p) for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMG_EXT]
    # Predict từng ảnh: với list đường dẫn, Ultralytics 8.4 trên CPU gom cả list thành một batch và hết RAM
    for r in (model.predict(q, imgsz=640, conf=conf_keep, iou=0.6, verbose=False, device=device())[0] for q in paths):
        p = Path(r.path)
        h, w = r.orig_shape
        preds = list(zip(r.boxes.cls.cpu().numpy().astype(int).tolist(), r.boxes.conf.cpu().numpy().tolist(),
                         r.boxes.xyxy.cpu().numpy().tolist()))
        recs.append(dict(image=p.name, w=w, h=h, gts=read_gt(lab_dir / f"{p.stem}.txt"), preds=preds))
    return recs


def match_boxes(rec, conf=0.25, iou_thr=0.5):
    """Mỗi hộp thật: có hộp dự đoán cùng lớp, conf >= conf, IoU >= iou_thr hay không."""
    preds = [(c, s, np.array(b)) for c, s, b in rec["preds"] if s >= conf]
    used, hits = set(), []
    for g in rec["gts"]:
        gb = xywhn_to_xyxy(g, rec["w"], rec["h"])
        best, bi = 0, None
        for i, (c, s, b) in enumerate(preds):
            if i in used or c != g[0]:
                continue
            v = iou(gb, b)
            if v > best:
                best, bi = v, i
        ok = bi is not None and best >= iou_thr
        if ok:
            used.add(bi)
        hits.append(ok)
    return hits, [p for i, p in enumerate(preds) if i not in used]


def image_ok(rec, defect_ids, thr):
    if defect_ids:
        s = max((sc for c, sc, _ in rec["preds"] if c in defect_ids), default=0.0)
        y = any(g[0] in defect_ids for g in rec["gts"])
        return (s >= thr) == y, s, y
    # Tầng 1: chỉ chấm ảnh có đúng một loại sản phẩm (giống evaluate.py); ảnh khác trả về ok=None
    cls = {g[0] for g in rec["gts"]}
    good = [(sc, c) for c, sc, _ in rec["preds"] if sc >= 0.25]
    top_s, top = max(good) if good else (0.0, -1)
    if len(cls) != 1:
        return None, top_s, (cls, top)
    return top in cls, top_s, (cls, top)


def bin_table(df, col, labels, value_col, cuts=None):
    q = cuts if cuts is not None else df[col].quantile([1 / 3, 2 / 3]).tolist()
    b = pd.cut(df[col], [-np.inf, *q, np.inf], labels=labels)
    rows = []
    for lab in labels:
        sub = df[b == lab][value_col].dropna()
        k, n = int(sub.sum()), len(sub)
        lo, hi = wilson_interval(k, n) if n else (0, 0)
        rows.append(dict(group=col, bin=lab, n=n, rate=k / n if n else np.nan, ci_lo=lo, ci_hi=hi,
                         range=f"{df[b == lab][col].min():.3g}–{df[b == lab][col].max():.3g}" if n else ""))
    return rows


def part_cond_errors(name, out, cfg):
    from ultralytics import YOLO

    w, summ = best_weights(name)
    names = class_names(DATA / name / "data.yaml")
    defect_ids = [names.index(n) for n in cfg.get("defect_classes") or [] if n in names]
    thr = summ["image_level"].get("val_threshold", 0.25) if defect_ids else 0.25
    model = YOLO(str(w))
    recs = predict_test(model, name, DATA / name / "test" / "images", DATA / name / "test" / "labels", defect_ids)
    feats = pd.read_csv(out / "image_stats.csv")
    feats = feats[feats.split == "test"].set_index("image")
    box_rows, img_rows = [], []
    for r in recs:
        hits, extra = match_boxes(r)
        f = feats.loc[r["image"]] if r["image"] in feats.index else {}
        for g, ok in zip(r["gts"], hits):
            box_rows.append(dict(image=r["image"], cls=names[g[0]], area=g[3] * g[4], hit=ok,
                                 brightness=f.get("brightness"), sharpness=f.get("sharpness"), contrast=f.get("contrast")))
        ok, score, y = image_ok(r, defect_ids, thr)
        if defect_ids:
            note = (f"Bỏ sót: điểm lỗi {score:.2f} < ngưỡng {thr:.2f}" if y else f"Báo nhầm: điểm lỗi {score:.2f}")
        else:
            truth, top = y
            note = ("Không thấy sản phẩm (conf < 0,25)" if top == -1 else
                    f"Nhầm: thấy {names[top]} ({score:.2f}), đúng là {names[next(iter(truth))]}" if truth else "")
        img_rows.append(dict(image=r["image"], ok=ok, score=score, n_extra=len(extra), note=note,
                             y=bool(y) if defect_ids else None,
                             brightness=f.get("brightness"), sharpness=f.get("sharpness"), contrast=f.get("contrast")))
    bdf, idf = pd.DataFrame(box_rows), pd.DataFrame(img_rows)
    bdf.to_csv(out / "box_hits_test.csv", index=False)
    rows = []
    rows += bin_table(bdf, "area", ["nhỏ (<2%)", "vừa (2–10%)", "lớn (>10%)"], "hit", cuts=[0.02, 0.10])
    for col, labs in [("brightness", ["tối", "trung bình", "sáng"]), ("contrast", ["thấp", "trung bình", "cao"]),
                      ("sharpness", ["mờ", "trung bình", "nét"])]:
        rows += bin_table(bdf, col, labs, "hit")
    cond = pd.DataFrame(rows)
    cond.to_csv(out / "recall_by_condition.csv", index=False)
    print(cond.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 4, figsize=(18, 3.6), sharey=True)
    for a, (g, title) in zip(ax, [("area", "Kích thước vật thể"), ("brightness", "Độ sáng ảnh"),
                                  ("contrast", "Độ tương phản"), ("sharpness", "Độ nét")]):
        sub = cond[cond.group == g]
        x = np.arange(len(sub))
        a.bar(x, sub.rate, color=BLUE, width=0.6)
        a.errorbar(x, sub.rate, yerr=[np.clip(sub.rate - sub.ci_lo, 0, None), np.clip(sub.ci_hi - sub.rate, 0, None)], fmt="none", ecolor="#52514e", capsize=4)
        for xi, (r_, n_) in enumerate(zip(sub.rate, sub.n)):
            a.text(xi, 0.03, f"n={n_}", ha="center", color="white", fontsize=9)
        a.set_xticks(x, sub.bin)
        a.set_title(title)
        a.set_ylim(0, 1.05)
    ax[0].set_ylabel("Recall theo hộp (IoU ≥ 0,5)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "recall_by_condition.png", dpi=150)
    plt.close(fig)

    # Ảnh lỗi minh hoạ
    idf = idf[idf.ok.notna()].copy()
    idf["ok"] = idf.ok.astype(bool)
    bad = idf[~idf.ok].copy()
    if defect_ids:
        fn = bad[bad.y.astype(bool)].sort_values("score").head(4)
        fp = bad[~bad.y.astype(bool)].sort_values("score", ascending=False).head(4)
        sel = pd.concat([fn, fp])
    else:
        sel = bad.sort_values("score").head(8)
    pick, tags = list(sel.image), list(sel.note)
    draw_gallery(recs, pick, tags, names, thr if defect_ids else 0.25, out / "figures" / "error_gallery.jpg", defect_ids)
    idf.to_csv(out / "image_errors.csv", index=False)
    json.dump(dict(n_images=len(idf), n_wrong=int((~idf.ok).sum()), shown=pick), open(out / "error_gallery.json", "w",
                                                                                     encoding="utf-8"), ensure_ascii=False, indent=2)


def draw_gallery(recs, pick, tags, names, thr, path, defect_ids, size=420, cols=4):
    """Thu nhỏ ảnh trước rồi mới vẽ hộp, để chữ đọc được khi in. Xanh lá: nhãn thật. Cam: dự đoán."""
    by = {r["image"]: r for r in recs}
    tiles, f, head = [], font(14), 44
    for name, tag in zip(pick, tags):
        r = by[name]
        im = Image.open(find_img(name)).convert("RGB")
        k = size / max(im.size)
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))))
        d = ImageDraw.Draw(im)

        def label(xy, text, color):
            x, y = xy
            tb = d.textbbox((x, y), text, font=f)
            d.rectangle(tb, fill=color)
            d.text((x, y), text, fill="white", font=f)

        for g in r["gts"]:
            b = (xywhn_to_xyxy(g, r["w"], r["h"]) * k).tolist()
            d.rectangle(b, outline=(27, 175, 122), width=3)
            label((b[0] + 2, max(0, b[3] - 18)), VI.get(names[g[0]], names[g[0]]), (27, 140, 100))
        for c, sc, b in r["preds"]:
            if sc < (thr - 0.1 if c in defect_ids else 0.25):
                continue
            b = [v * k for v in b]
            d.rectangle(b, outline=(235, 104, 52), width=3)
            label((b[0] + 2, b[1] + 2), f"{VI.get(names[c], names[c])} {sc:.2f}", (200, 80, 30))
        tile = Image.new("RGB", (size, size + head), "white")
        tile.paste(im, ((size - im.width) // 2, head + (size - im.height) // 2))
        td = ImageDraw.Draw(tile)
        words, lines = tag.split(), [""]
        for w in words:  # xuống dòng chú thích
            if td.textlength(lines[-1] + " " + w, font=font(15)) > size - 10:
                lines.append(w)
            else:
                lines[-1] = (lines[-1] + " " + w).strip()
        for li, line in enumerate(lines[:2]):
            td.text((6, 3 + li * 19), line, fill=(20, 20, 20), font=font(15))
        tiles.append(tile)
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    grid = Image.new("RGB", (cols * size + (cols - 1) * 6, rows * (size + head) + (rows - 1) * 6), (200, 200, 200))
    for i, t in enumerate(tiles):
        grid.paste(t, ((i % cols) * (size + 6), (i // cols) * (size + head + 6)))
    grid.save(path, quality=92)


_IMG_INDEX: dict[str, Path] = {}


def find_img(name):
    return _IMG_INDEX[name]


# ---------- 3. Độ bền ----------


def build_robust(name):
    src = DATA / name / "test"
    root = DATA / "robust" / name
    for key, (_, fn) in PERTURB.items():
        dst = root / key
        if (dst / "data.yaml").exists():
            continue
        (dst / "test" / "images").mkdir(parents=True, exist_ok=True)
        shutil.copytree(src / "labels", dst / "test" / "labels", dirs_exist_ok=True)
        for p in sorted((src / "images").iterdir()):
            im = cv2.imread(str(p))
            cv2.imwrite(str(dst / "test" / "images" / f"{p.stem}.jpg"), fn(im), [cv2.IMWRITE_JPEG_QUALITY, 95])
        names = class_names(DATA / name / "data.yaml")
        yaml.safe_dump(dict(path=str(dst), train="test/images", val="test/images", test="test/images",
                            names={i: n for i, n in enumerate(names)}), open(dst / "data.yaml", "w", encoding="utf-8"),
                       allow_unicode=True, sort_keys=False)
    return root


def part_robust_val(name, out):
    from ultralytics import YOLO

    w, _ = best_weights(name)
    root = build_robust(name)
    rows = []
    for key, (label, _) in PERTURB.items():
        r = YOLO(str(w)).val(data=str(root / key / "data.yaml"), split="test", imgsz=640, batch=8, conf=0.001, iou=0.6,
                             plots=False, verbose=False, device=device(), project=str(RUNS / name), name=f"robust_{key}",
                             exist_ok=True)
        rows.append(dict(key=key, perturbation=label, P=r.box.mp, R=r.box.mr, mAP50=r.box.map50, mAP50_95=r.box.map))
    pd.DataFrame(rows).to_csv(out / "robustness_box.csv", index=False)


def part_robust_pred(name, out, cfg):
    from ultralytics import YOLO

    w, summ = best_weights(name)
    names = class_names(DATA / name / "data.yaml")
    defect_ids = [names.index(n) for n in cfg.get("defect_classes") or [] if n in names]
    thr = summ["image_level"].get("val_threshold", 0.25) if defect_ids else 0.25
    root = DATA / "robust" / name
    model = YOLO(str(w))
    rows = []
    for key, (label, _) in PERTURB.items():
        recs = predict_test(model, name, root / key / "test" / "images", root / key / "test" / "labels", defect_ids)
        oks = [o for o in (image_ok(r, defect_ids, thr) for r in recs) if o[0] is not None]
        row = dict(key=key, image_acc=float(np.mean([o[0] for o in oks])))
        if defect_ids:
            y = np.array([o[2] for o in oks])
            s = np.array([o[1] for o in oks])
            row.update(recall=float((s[y] >= thr).mean()), specificity=float((s[~y] < thr).mean()))
        rows.append(row)
    img = pd.DataFrame(rows)
    box = pd.read_csv(out / "robustness_box.csv")
    df = box.merge(img, on="key")
    df.to_csv(out / "robustness.csv", index=False)
    print(df.round(3).to_string(index=False))
    # Hình: ví dụ biến đổi + mức giảm mAP50
    ex = sorted((root / "goc" / "test" / "images").iterdir())[len(list((root / "goc" / "test" / "images").iterdir())) // 3]
    fig = plt.figure(figsize=(18, 6.2))
    for i, key in enumerate(PERTURB):
        a = fig.add_subplot(2, 8, i + 1)
        a.imshow(cv2.cvtColor(cv2.imread(str(root / key / "test" / "images" / ex.name)), cv2.COLOR_BGR2RGB))
        a.set_title(PERTURB[key][0], fontsize=8.5)
        a.axis("off")
    a = fig.add_subplot(2, 1, 2)
    x = np.arange(len(df))
    a.bar(x - 0.2, df.mAP50, 0.4, color=BLUE, label="mAP50 (hộp)")
    a.bar(x + 0.2, df.image_acc, 0.4, color=ORANGE, label="Độ đúng mức ảnh")
    for xi, (m, ia) in enumerate(zip(df.mAP50, df.image_acc)):
        a.text(xi - 0.2, m + 0.01, f"{m:.2f}", ha="center", fontsize=8)
        a.text(xi + 0.2, ia + 0.01, f"{ia:.2f}", ha="center", fontsize=8)
    a.set_xticks(x, df.perturbation, fontsize=9)
    a.set_ylim(0, 1.1)
    a.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "figures" / "robustness.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--part", default="all", choices=["all", "stats", "cond", "robust_val", "robust_pred"])
    args = ap.parse_args()
    cfg = load_cfg(args.cfg)
    name = cfg["name"]
    out = result_dir(name)
    for p in (DATA / name / "test" / "images").iterdir():
        _IMG_INDEX[p.name] = p
    if args.part == "all":
        for part in ("stats", "cond", "robust_val", "robust_pred"):
            subprocess.run([sys.executable, __file__, "--cfg", args.cfg, "--part", part], check=True)
        return
    {"stats": lambda: part_stats(name, out), "cond": lambda: part_cond_errors(name, out, cfg),
     "robust_val": lambda: part_robust_val(name, out), "robust_pred": lambda: part_robust_pred(name, out, cfg)}[args.part]()


if __name__ == "__main__":
    main()
