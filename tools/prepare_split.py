"""Gom ảnh Roboflow, gom nhóm chống rò rỉ, chia lại train/val/test 70/15/15.

Logic chuyển từ notebooks/02_deformed_bottles_kaggle.ipynb (repo giữa kì):
* Ảnh cùng tên gốc (bỏ hậu tố `.rf.<hash>`) hoặc trùng MD5 thuộc cùng một nhóm.
* StratifiedGroupKFold: mỗi nhóm nằm trọn trong một tập, giữ tỉ lệ nhãn.
* Val/test chỉ giữ một ảnh mỗi nhóm. Với `dedupe_train: true`, train cũng vậy
  (Ultralytics đã augment online nên bản augment sẵn của Roboflow chỉ làm train chậm).
* Polygon được quy về bbox bao ngoài.

    python tools/prepare_split.py --cfg brand
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from common import DATA, IMG_EXT, class_names, load_cfg, result_dir


def base_name(p) -> str:
    return re.sub(r"\.rf\.[0-9a-fA-F]+$", "", Path(p).stem)


def md5(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(raw: Path) -> tuple[pd.DataFrame, list[str]]:
    names = class_names(raw / "data.yaml")
    rows = []
    for sd in sorted(p for p in raw.iterdir() if (p / "images").is_dir()):
        for img in sorted((sd / "images").iterdir()):
            if img.suffix.lower() in IMG_EXT:
                lab = sd / "labels" / f"{img.stem}.txt"
                rows.append(dict(src_split=sd.name, img=str(img), label=str(lab) if lab.exists() else None))
    df = pd.DataFrame(rows)
    assert len(df), f"Không có ảnh trong {raw}"
    sizes = []
    for p in df.img:
        with Image.open(p) as im:
            sizes.append(im.size)
    df[["width", "height"]] = pd.DataFrame(sizes, index=df.index)
    df["md5"] = [md5(p) for p in df.img]
    df["base"] = df.img.map(base_name)
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for b, h in zip(df.base, df.md5):
        parent[find("b:" + b)] = find("h:" + h)
    df["group"] = [find("b:" + b) for b in df.base]
    return df, names


def read_boxes(df: pd.DataFrame, names: list[str]):
    rows, bad = [], []
    for i, r in df.iterrows():
        if not r.label:
            continue
        for ln, line in enumerate(open(r.label, encoding="utf-8").read().splitlines()):
            v = line.split()
            if not v:
                continue
            try:
                c, xy = int(float(v[0])), list(map(float, v[1:]))
            except ValueError:
                bad.append((r.img, ln, "không đọc được"))
                continue
            if len(xy) == 4:
                xc, yc, w, h = xy
                kind = "box"
            elif len(xy) >= 6 and len(xy) % 2 == 0:
                xs, ys = xy[0::2], xy[1::2]
                xc, yc = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                w, h = max(xs) - min(xs), max(ys) - min(ys)
                kind = "polygon"
            else:
                bad.append((r.img, ln, "sai số cột"))
                continue
            if not 0 <= c < len(names):
                bad.append((r.img, ln, f"class id {c} ngoài phạm vi"))
                continue
            if w <= 0 or h <= 0:
                bad.append((r.img, ln, "w/h <= 0"))
                continue
            rows.append(dict(idx=i, cls=c, name=names[c], xc=xc, yc=yc, w=w, h=h, kind=kind))
    boxes = pd.DataFrame(rows, columns=["idx", "cls", "name", "xc", "yc", "w", "h", "kind"])
    return boxes, bad


def add_strata(df, boxes, names, defect_classes):
    defect_ids = [names.index(n) for n in defect_classes if n in names]
    df["n_boxes"] = boxes.groupby("idx").size().reindex(df.index, fill_value=0)
    df["positive"] = boxes[boxes.cls.isin(defect_ids)].groupby("idx").size().reindex(df.index, fill_value=0) > 0
    sub = boxes[boxes.cls.isin(defect_ids)] if defect_ids else boxes
    combo = sub.groupby("idx").name.agg(lambda s: "+".join(sorted(set(s))))
    df["strat"] = combo.reindex(df.index).fillna("normal" if defect_ids else "background")
    rare = df.strat.value_counts()
    df.loc[df.strat.isin(rare[rare < 10].index), "strat"] = "other"
    return defect_ids


def group_split(sub, frac, seed):
    k = max(2, round(1 / frac))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    rest, hold = next(sgkf.split(sub, sub.strat, sub.group))
    return sub.index[rest], sub.index[hold]


def assign_clips(df, cfg):
    """Ảnh cắt từ cùng một video (clip) nằm trọn trong một tập.

    Các frame liền nhau gần như trùng nhau, nên chia theo frame sẽ rò rỉ. Với mỗi nhãn chính của clip:
    1 clip vào test, 1 clip vào val nếu nhãn có từ 3 clip, còn lại vào train.
    """
    rx = re.compile(cfg["clip_regex"])
    df["clip"] = df.base.map(lambda b: m.group(1) if (m := rx.match(b)) else None)
    clips = df.dropna(subset=["clip"])
    label = clips.groupby("clip").strat.agg(lambda s: s.value_counts().idxmax())
    rng = np.random.default_rng(cfg["seed"])
    assign = {}
    for _, members in label.groupby(label):
        ids = sorted(members.index)
        rng.shuffle(ids)
        assign[ids[0]] = "test"
        rest = ids[1:]
        if len(ids) >= 3:
            assign[rest.pop(0)] = "val"
        for c in rest:
            assign[c] = "train"
    return df["clip"].map(assign), label


def split(df, cfg):
    df["split"] = None
    still = df
    if cfg.get("clip_regex"):
        by_clip, _ = assign_clips(df, cfg)
        df.loc[by_clip.notna(), "split"] = by_clip[by_clip.notna()]
        still = df[by_clip.isna()]  # ảnh tĩnh chia theo nhóm như bình thường
    rest_idx, test_idx = group_split(still, cfg["test_frac"], cfg["seed"])
    train_idx, val_idx = group_split(still.loc[rest_idx], cfg["val_frac"] / (1 - cfg["test_frac"]), cfg["seed"])
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"
    # Ưu tiên ảnh từ split valid/test gốc (không bị augment), rồi theo tên
    df["pref"] = (~df.src_split.isin(["valid", "val", "test"])).astype(int)
    keep_one = ["val", "test"] + (["train"] if cfg.get("dedupe_train") else [])
    held = df[df.split.isin(keep_one)].sort_values(["pref", "img"])
    drop = held.index[held.duplicated("group")]
    df.loc[drop, "split"] = None
    used = df[df.split.notna()]
    for col in ["group", "md5"] + (["clip"] if "clip" in df else []):
        s = used.dropna(subset=[col]).groupby(col).split.nunique()
        assert (s == 1).all(), f"Rò rỉ theo {col}: {s[s > 1].index[:5].tolist()}"
    return len(drop)


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)  # hard link trên NTFS, không tốn dung lượng
    except OSError:
        shutil.copy2(src, dst)


def materialize(df, boxes, names, out: Path):
    shutil.rmtree(out, ignore_errors=True)
    gt = {i: g[["cls", "xc", "yc", "w", "h"]].values.tolist() for i, g in boxes.groupby("idx")}
    df["path"] = None
    for i, r in df[df.split.notna()].iterrows():
        fname = f"{r.src_split}__{Path(r.img).name}"
        dst = out / r.split / "images" / fname
        link(r.img, dst)
        lab = out / r.split / "labels" / f"{Path(fname).stem}.txt"
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text("\n".join(f"{int(c)} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in gt.get(i, ())))
        df.at[i, "path"] = str(dst)
    data_yaml = out / "data.yaml"
    yaml.safe_dump(dict(path=str(out), train="train/images", val="val/images", test="test/images",
                        names={i: n for i, n in enumerate(names)}),
                   open(data_yaml, "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
    return data_yaml


def plot_classes(df, boxes, names, path):
    used = df[df.split.notna()]
    b = boxes[boxes.idx.isin(used.index)].copy()
    b["split"] = used.loc[b.idx, "split"].values
    tab = pd.crosstab(b.name, b.split).reindex(index=names, columns=["train", "val", "test"], fill_value=0)
    fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(names) + 3), 4))
    tab.plot.bar(ax=ax, color=["#2a78d6", "#eb6834", "#1baf7a"], width=0.8)
    ax.set_ylabel("số bbox")
    ax.set_xlabel("")
    ax.set_title("Số bbox theo lớp và tập")
    ax.tick_params(axis="x", rotation=35)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    args = ap.parse_args()
    cfg = load_cfg(args.cfg)
    raw = DATA / "raw" / cfg.get("raw", cfg["name"])
    out = result_dir(cfg["name"])

    df, names = scan(raw)
    boxes, bad = read_boxes(df, names)
    defect_ids = add_strata(df, boxes, names, cfg.get("defect_classes") or [])
    n_drop = split(df, cfg)
    data_yaml = materialize(df, boxes, names, DATA / cfg["name"])

    used = df[df.split.notna()]
    g = df.groupby("group").size()
    quality = {
        "images_raw": len(df), "groups": int(df.group.nunique()), "groups_gt1": int((g > 1).sum()),
        "md5_duplicates": int(df.md5.duplicated(keep=False).sum()), "no_label_file": int(df.label.isna().sum()),
        "background_images": int((df.n_boxes == 0).sum()), "boxes": len(boxes), "polygon_boxes": int((boxes.kind == "polygon").sum()),
        "bad_lines": len(bad), "dropped_duplicates": n_drop, "leakage": 0,
        "split_images": used.split.value_counts().reindex(["train", "val", "test"]).fillna(0).astype(int).to_dict(),
        "split_boxes": used.groupby("split").n_boxes.sum().reindex(["train", "val", "test"]).fillna(0).astype(int).to_dict(),
        "defect_classes": [names[i] for i in defect_ids], "classes": names,
        "split_by": "clip (video) + nhóm ảnh" if cfg.get("clip_regex") else "nhóm ảnh (tên gốc + MD5)",
    }
    if "clip" in df:
        uc = used.dropna(subset=["clip"])
        quality["clips_total"] = int(df["clip"].nunique())
        quality["still_images"] = int(df["clip"].isna().sum())
        quality["split_clips"] = uc.groupby("split")["clip"].nunique().reindex(["train", "val", "test"]).fillna(0).astype(int).to_dict()
        quality["clip_label_split"] = (uc.groupby("clip").agg(split=("split", "first"), frames=("img", "size"),
                                                              label=("strat", lambda s: s.value_counts().idxmax()))
                                       .reset_index().to_dict("records"))
    json.dump(quality, open(out / "data_quality.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    cols = ["img", "src_split", "group", "strat", "positive", "split", "path"] + (["clip"] if "clip" in df else [])
    used[cols].to_csv(out / "split.csv", index=False)
    tab = plot_classes(df, boxes, names, out / "figures" / "class_distribution.png")
    tab.to_csv(out / "class_distribution.csv")
    if bad:
        pd.DataFrame(bad, columns=["img", "line", "error"]).to_csv(out / "bad_labels.csv", index=False)
    print(json.dumps(quality, indent=2, ensure_ascii=False))
    print(tab)
    print("data.yaml:", data_yaml)


if __name__ == "__main__":
    main()
