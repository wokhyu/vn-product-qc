"""Đánh giá model đã finetune.

    python tools/evaluate.py --cfg defect            # chọn model trên val, đánh giá test, mức ảnh, latency
    python tools/evaluate.py --cfg brand --gold      # thêm đánh giá trên gold test do nhóm gán nhãn

Mọi số ghi vào results/<name>/. Slide và báo cáo chỉ lấy số từ các file này.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn import metrics as skm
from ultralytics import YOLO

from common import DATA, ROOT, RUNS, class_names, device, load_cfg, result_dir
from qc_utils import wilson_interval


def trained_models(name):
    return {p.parents[1].name: p for p in sorted((RUNS / name).glob("*/weights/best.pt"))
            if not p.parents[1].name.startswith(("_", "val_", "test_", "gold_"))}


def box_row(r):
    mp, mr = float(r.box.mp), float(r.box.mr)
    return dict(P=mp, R=mr, F1=2 * mp * mr / max(mp + mr, 1e-9), mAP50=float(r.box.map50), mAP50_95=float(r.box.map))


def per_class(r, names):
    return pd.DataFrame([dict(lop=names[c], P=float(r.box.p[i]), R=float(r.box.r[i]), F1=float(r.box.f1[i]),
                              mAP50=float(r.box.ap50[i]), mAP50_95=float(r.box.ap[i]))
                         for i, c in enumerate(r.box.ap_class_index)])


def copy_plots(src: Path, dst: Path, prefix: str):
    for pat in ["confusion_matrix_normalized.png", "*PR_curve.png", "*F1_curve.png", "val_batch0_pred.jpg",
                "val_batch1_pred.jpg", "val_batch0_labels.jpg", "results.png", "labels.jpg"]:
        for f in src.glob(pat):
            shutil.copy(f, dst / f"{prefix}_{f.name}")


def read_gt(label_path: Path):
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if len(v) == 5:
            out.append(int(v[0]))
    return out


def predict_scores(model, paths, defect_ids, imgsz):
    """Điểm lỗi mức ảnh = conf cao nhất của lớp lỗi; kèm lớp có conf cao nhất (cho brand)."""
    scores, top_cls = [], []
    # Predict từng ảnh: với list đường dẫn, Ultralytics 8.4 trên CPU gom cả list thành một batch và hết RAM
    for r in (model.predict(p, imgsz=imgsz, conf=0.001, iou=0.6, verbose=False, device=device())[0] for p in paths):
        c = r.boxes.cls.cpu().numpy().astype(int)
        s = r.boxes.conf.cpu().numpy()
        mask = np.isin(c, defect_ids)
        scores.append(float(s[mask].max()) if mask.any() else 0.0)
        top_cls.append((int(c[s.argmax()]), float(s.max())) if len(s) else (-1, 0.0))
    return np.array(scores), top_cls


def confusion_at(y, s, thr):
    yp = (s >= thr).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y, yp, labels=[0, 1]).ravel()
    rec_ci = wilson_interval(int(tp), int(tp + fn))
    prec_ci = wilson_interval(int(tp), int(tp + fp)) if tp + fp else (0.0, 0.0)
    return dict(threshold=round(float(thr), 4), accuracy=(tp + tn) / len(y), precision=tp / max(tp + fp, 1),
                precision_ci=prec_ci, recall=tp / max(tp + fn, 1), recall_ci=rec_ci,
                specificity=tn / max(tn + fp, 1), F1=2 * tp / max(2 * tp + fp + fn, 1),
                TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn))


def image_level_defect(model, data_dir, defect_ids, imgsz, out):
    def load(split):
        imgs = sorted((data_dir / split / "images").iterdir())
        y = np.array([int(any(c in defect_ids for c in read_gt(data_dir / split / "labels" / f"{p.stem}.txt")))
                      for p in imgs])
        s, _ = predict_scores(model, [str(p) for p in imgs], defect_ids, imgsz)
        return imgs, y, s

    _, yv, sv = load("val")
    imgs, yt, st = load("test")
    pv, rv, tv = skm.precision_recall_curve(yv, sv)
    f1v = 2 * pv[:-1] * rv[:-1] / np.clip(pv[:-1] + rv[:-1], 1e-9, None)
    thr = float(tv[np.argmax(f1v)])
    res = dict(n_test=len(yt), n_defect=int(yt.sum()), ROC_AUC=float(skm.roc_auc_score(yt, st)),
               PR_AUC=float(skm.average_precision_score(yt, st)), val_threshold=thr,
               at_val_threshold=confusion_at(yt, st, thr), at_default_0_25=confusion_at(yt, st, 0.25))
    fpr, tpr, _ = skm.roc_curve(yt, st)
    pt, rt, _ = skm.precision_recall_curve(yt, st)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(fpr, tpr, color="#2a78d6", lw=2)
    ax[0].plot([0, 1], [0, 1], color="#8a8984", ls="--", lw=1)
    ax[0].set(title=f"ROC (test), AUC = {res['ROC_AUC']:.3f}", xlabel="FPR", ylabel="TPR")
    ax[1].plot(rt, pt, color="#2a78d6", lw=2)
    ax[1].set(title=f"Precision-Recall (test), AP = {res['PR_AUC']:.3f}", xlabel="recall", ylabel="precision")
    bins = np.linspace(0, 1, 26)
    ax[2].hist(st[yt == 0], bins=bins, color="#2a78d6", histtype="step", lw=2, label="không lỗi")
    ax[2].hist(st[yt == 1], bins=bins, color="#eb6834", histtype="step", lw=2, label="có lỗi")
    ax[2].axvline(thr, color="#52514e", ls="--", lw=1.5)
    ax[2].set(title=f"Điểm lỗi mức ảnh, ngưỡng val = {thr:.2f}")
    ax[2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "image_level_curves.png", dpi=150)
    plt.close(fig)
    scores = pd.DataFrame(dict(image=[p.name for p in imgs], defect=yt, score=st))
    split_csv = out / "split.csv"
    if split_csv.exists():
        sp = pd.read_csv(split_csv)
        if "clip" in sp:
            # Frame cùng video gần như trùng nhau: đơn vị độc lập là video, không phải frame
            sp["image"] = sp.path.map(lambda p: Path(p).name)
            scores = scores.merge(sp[["image", "clip", "strat"]], on="image", how="left")
            scores["flag_val_thr"] = scores.score >= thr
            scores["flag_0_25"] = scores.score >= 0.25
            per = (scores.assign(unit=scores["clip"].fillna(-1).astype("int64").astype(str).replace("-1", "ảnh tĩnh"))
                   .groupby("unit").agg(label=("strat", lambda s: s.value_counts().idxmax()), frames=("image", "size"),
                                        defect=("defect", "max"), mean_score=("score", "mean"),
                                        flagged_val_thr=("flag_val_thr", "mean"), flagged_0_25=("flag_0_25", "mean"))
                   .reset_index())
            per.to_csv(out / "per_clip.csv", index=False)
            res["per_clip"] = per.to_dict("records")
    scores.to_csv(out / "image_level_scores.csv", index=False)
    return res


def image_level_brand(model, data_dir, names, imgsz, out, split="test", tag="test", conf=0.25):
    """Ảnh có đúng một lớp sản phẩm: lớp có conf cao nhất phải trùng lớp thật."""
    imgs = sorted((data_dir / split / "images").iterdir())
    keep, gt = [], []
    for p in imgs:
        cls = set(read_gt(data_dir / split / "labels" / f"{p.stem}.txt"))
        if len(cls) == 1:
            keep.append(str(p))
            gt.append(cls.pop())
    _, top = predict_scores(model, keep, [], imgsz)
    pred = [c if s >= conf else -1 for c, s in top]
    correct = sum(int(a == b) for a, b in zip(gt, pred))
    labels = list(range(len(names))) + [-1]
    cm = skm.confusion_matrix(gt, pred, labels=labels)
    pd.DataFrame(cm, index=names + ["(không thấy)"], columns=names + ["(không thấy)"]).to_csv(out / f"brand_image_confusion_{tag}.csv")
    return dict(n_images=len(gt), correct=correct, accuracy=correct / max(len(gt), 1),
                accuracy_ci=wilson_interval(correct, len(gt)), missed=int(sum(p == -1 for p in pred)), conf=conf)


def latency(model, paths, imgsz, dev):
    for p in paths[:5]:
        model.predict(p, imgsz=imgsz, verbose=False, device=dev)
    lat = []
    for p in paths:
        if dev != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(p, imgsz=imgsz, verbose=False, device=dev)
        if dev != "cpu":
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) * 1000)
    lat = np.array(lat)
    name = torch.cuda.get_device_name(0) if dev != "cpu" else "CPU"
    return dict(device=name, n=len(lat), mean_ms=float(lat.mean()), p50_ms=float(np.percentile(lat, 50)),
                p95_ms=float(np.percentile(lat, 95)), fps=float(1000 / lat.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--gold", action="store_true", help="đánh giá thêm trên data/gold_<name>")
    ap.add_argument("--phase", choices=["all", "val", "predict"], default="all")
    args = ap.parse_args()
    cfg = load_cfg(args.cfg)
    name, imgsz, dev = cfg["name"], cfg["imgsz"], device()
    data_dir = DATA / name
    data_yaml = data_dir / "data.yaml"
    names = class_names(data_yaml)
    defect_ids = [names.index(n) for n in cfg.get("defect_classes") or [] if n in names]
    out = result_dir(name)
    figs = out / "figures"
    models = trained_models(name)
    assert models, "Chưa có model nào trong runs/"
    gold_yaml = DATA / f"gold_{name}" / "data.yaml"
    use_gold = args.gold and gold_yaml.exists()

    if args.phase in ("all", "val"):
        # 1. Chọn model trên val
        sel = []
        for m, p in models.items():
            model = YOLO(p)
            r = model.val(data=str(data_yaml), split="val", imgsz=imgsz, batch=cfg["batch"], plots=False, verbose=False,
                          project=str(RUNS / name), name=f"val_{m}", exist_ok=True, device=dev)
            res = pd.read_csv(p.parents[1] / "results.csv")
            sel.append(dict(model=m, params_M=round(sum(x.numel() for x in model.model.parameters()) / 1e6, 2),
                            epochs_run=len(res), **box_row(r), infer_ms=r.speed["inference"]))
            copy_plots(p.parents[1], figs, f"train_{m}")
        sel = pd.DataFrame(sel).set_index("model")
        # Chọn mAP50-95 cao nhất trên val; nếu model nhỏ hơn kém không quá select_tolerance thì lấy model nhỏ hơn,
        # vì demo chạy hai model mỗi frame trên laptop
        tol = float(cfg.get("select_tolerance", 0))
        near = sel[sel["mAP50_95"] >= sel["mAP50_95"].max() - tol]
        best_name = (near.sort_values(["params_M", "mAP50_95"], ascending=[True, False]).index[0] if tol
                     else sel["mAP50_95"].idxmax())
        sel["selected"] = sel.index == best_name
        sel.to_csv(out / "model_selection_val.csv")
        print(sel.round(4))
        # Kết quả test của mọi model, chỉ để tham khảo (không dùng để chọn)
        rows = []
        for m, p in models.items():
            r = YOLO(p).val(data=str(data_yaml), split="test", imgsz=imgsz, batch=cfg["batch"], conf=0.001, iou=0.6,
                            plots=False, verbose=False, project=str(RUNS / name), name=f"test_{m}", exist_ok=True, device=dev)
            rows.append(dict(model=m, **box_row(r)))
        pd.DataFrame(rows).to_csv(out / "test_all_models.csv", index=False)

        # 2. Test
        tm = YOLO(models[best_name]).val(data=str(data_yaml), split="test", imgsz=imgsz, batch=cfg["batch"], conf=0.001,
                                         iou=0.6, plots=True, project=str(RUNS / name), name="test_eval", exist_ok=True,
                                         device=dev)
        pc = per_class(tm, names)
        pc.to_csv(out / "test_metrics_per_class.csv", index=False)
        copy_plots(Path(tm.save_dir), figs, "test")
        summary = dict(best_model=best_name, test=box_row(tm), test_per_class=pc.to_dict("records"))
        print(pc.round(4))

        # 3. Gold test do nhóm gán nhãn (mức hộp)
        if use_gold:
            gm = YOLO(models[best_name]).val(data=str(gold_yaml), split="test", imgsz=imgsz, batch=cfg["batch"],
                                             conf=0.001, iou=0.6, plots=True, project=str(RUNS / name), name="gold_eval",
                                             exist_ok=True, device=dev)
            per_class(gm, names).to_csv(out / "gold_metrics_per_class.csv", index=False)
            copy_plots(Path(gm.save_dir), figs, "gold")
            summary["gold"] = box_row(gm)
            print("gold:", json.dumps(summary["gold"], indent=2))
        json.dump(summary, open(out / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)
        if args.phase == "all":
            # Predict trong process mới: predict ngay sau val trong cùng process bị segfault trên Windows
            cmd = [sys.executable, __file__, "--cfg", args.cfg, "--phase", "predict"] + (["--gold"] if args.gold else [])
            subprocess.run(cmd, check=True)
        return

    # 4. Mức ảnh và tốc độ (phase predict)
    summary = json.load(open(out / "summary.json", encoding="utf-8"))
    best_name = summary["best_model"]
    best = YOLO(models[best_name])
    if defect_ids:
        summary["image_level"] = image_level_defect(best, data_dir, defect_ids, imgsz, out)
    else:
        summary["image_level"] = image_level_brand(best, data_dir, names, imgsz, out)
    print(json.dumps(summary["image_level"], indent=2, ensure_ascii=False, default=float))
    if use_gold and not defect_ids:
        summary["gold_image_level"] = image_level_brand(best, gold_yaml.parent, names, imgsz, out, tag="gold")
    paths = [str(p) for p in sorted((data_dir / "test" / "images").iterdir())[:50]]
    summary["speed"] = [latency(best, paths, imgsz, dev)] + ([latency(best, paths[:30], imgsz, "cpu")] if dev != "cpu" else [])
    for m in models:
        if m != best_name:
            summary.setdefault("speed_other", {})[m] = latency(YOLO(models[m]), paths, imgsz, dev)
    summary["env"] = dict(torch=torch.__version__, cuda=torch.version.cuda, imgsz=imgsz)
    json.dump(summary, open(out / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)
    wdir = ROOT / "weights"
    wdir.mkdir(exist_ok=True)
    shutil.copy(models[best_name], wdir / f"{name}.pt")  # demo nạp từ weights/<name>.pt
    print(json.dumps(summary["speed"], indent=2))


if __name__ == "__main__":
    main()
