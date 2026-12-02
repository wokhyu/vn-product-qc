"""Sinh bảng LaTeX và chép hình từ results/ sang report/ và slides/.

    python tools/make_report_assets.py

Mọi số trong báo cáo đi qua script này, không gõ tay.
"""
from __future__ import annotations

import json
import shutil

import pandas as pd

from common import RESULTS, ROOT

REPORT = ROOT / "report"
GEN = REPORT / "generated"
FIG = REPORT / "figures"
VI = {"losse_cap": "nắp lỏng", "no_cap": "mất nắp", "underfilled": "thiếu nước", "miss_label": "thiếu nhãn",
      "bottle": "chai", "normal": "chai tốt"}


KN = {"P": "P", "R": "R", "F1": "FOne", "mAP50": "MapFifty", "mAP50_95": "MapAll"}


def tex(s) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")]:
        s = s.replace(a, b)
    return s


def pct(x, d=1):
    return f"{100 * float(x):.{d}f}".replace(".", ",")


def num(x, d=3):
    return f"{float(x):.{d}f}".replace(".", ",")


def load(name, file):
    p = RESULTS / name / file
    if not p.exists():
        return None
    return json.load(open(p, encoding="utf-8")) if p.suffix == ".json" else pd.read_csv(p)


def table(header, rows, caption, label, align=None):
    align = align or "l" + "r" * (len(header) - 1)
    wide = len(header) > 6  # bảng nhiều cột: co theo bề rộng trang
    out = [r"\begin{table}[H]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\resizebox{\linewidth}{!}{%" if wide else "%",
           rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    out += [" & ".join(str(c) if str(c).startswith(("$", "\\")) else tex(c) for c in r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}" + ("}" if wide else ""), r"\end{table}", ""]
    return "\n".join(out)


def macros(d: dict) -> str:
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in d.items()) + "\n"


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    M, parts = {}, []

    for name, tag in [("brand", "Brand"), ("defect", "Defect"), ("defect_frame", "DefectFrame")]:
        card, q = load(name, "data_card.json"), load(name, "data_quality.json")
        if not card or not q:
            continue
        M[f"{tag}Url"] = card["url"]
        M[f"{tag}Ws"] = tex(card["workspace"])
        M[f"{tag}Proj"] = tex(card["project"])
        M[f"{tag}Ver"] = card["version"]
        M[f"{tag}License"] = tex(card.get("license") or "không ghi")
        M[f"{tag}NClass"] = len(card["classes"])
        M[f"{tag}RawImages"] = q["images_raw"]
        M[f"{tag}Groups"] = q["groups"]
        M[f"{tag}Boxes"] = q["boxes"]
        M[f"{tag}Dropped"] = q["dropped_duplicates"]
        for s in ("train", "val", "test"):
            M[f"{tag}{s.capitalize()}Img"] = q["split_images"][s]
        if "clips_total" in q:
            M[f"{tag}Clips"] = q["clips_total"]
            M[f"{tag}StillImages"] = q["groups"] - sum(c["frames"] for c in q["clip_label_split"])
            for s in ("train", "val", "test"):
                M[f"{tag}{s.capitalize()}Clips"] = q["split_clips"][s]
            cl = pd.DataFrame(q["clip_label_split"])
            cl["label"] = cl["label"].map(lambda x: VI.get(x, "chai tốt" if x == "normal" else x))
            tab = cl.groupby(["label", "split"]).frames.agg(["size", "sum"]).unstack("split").fillna(0).astype(int)
            rows = []
            for lab in tab.index:
                cells = [f"{tab.loc[lab, ('size', s)] if ('size', s) in tab.columns else 0} ({tab.loc[lab, ('sum', s)] if ('sum', s) in tab.columns else 0})"
                         for s in ("train", "val", "test")]
                rows.append([lab, *cells])
            parts.append(table(["Nhãn chính của video", "Train", "Val", "Test"], rows,
                               r"Số video (số frame) theo nhãn và tập sau khi chia theo video, dataset \texttt{defect}",
                               "tab:clips"))
        dist = load(name, "class_distribution.csv")
        if dist is not None:
            dist = dist.rename(columns={dist.columns[0]: "lop"})
            rows = [[VI.get(r.lop, r.lop), r.train, r.val, r.test, r.train + r.val + r.test] for r in dist.itertuples()]
            rows.append([r"\textbf{Tổng}", *[int(dist[c].sum()) for c in ("train", "val", "test")],
                         int(dist[["train", "val", "test"]].values.sum())])
            parts.append(table(["Lớp", "Train", "Val", "Test", "Tổng"], rows,
                               f"Số bbox theo lớp sau khi chia tập, dataset \\texttt{{{tex(name)}}}", f"tab:dist-{name}"))
        for f in (RESULTS / name / "figures").glob("*"):
            shutil.copy(f, FIG / f"{name}_{f.name}")

        sel = load(name, "model_selection_val.csv")
        if sel is not None:
            tst = load(name, "test_all_models.csv")
            tst = tst.set_index("model") if tst is not None else None
            rows = []
            for r in sel.itertuples():
                mark = r"\textbf{" + tex(r.model) + "}" if getattr(r, "selected", False) else r.model
                rows.append([mark, num(r.params_M, 2), r.epochs_run, num(r.P), num(r.R), num(r.mAP50), num(r.mAP50_95),
                             num(tst.loc[r.model, "mAP50_95"]) if tst is not None and r.model in tst.index else "--"])
            parts.append(table(["Model", "Tham số (M)", "Epoch", "P (val)", "R (val)", "mAP50 (val)", "mAP50-95 (val)",
                                "mAP50-95 (test)"], rows,
                               f"So sánh model, dataset \\texttt{{{tex(name)}}}. Model in đậm được chọn trên val; "
                               "cột test chỉ để tham khảo, không dùng để chọn", f"tab:val-{name}"))
        summ = load(name, "summary.json")
        if not summ:
            continue
        t = summ["test"]
        M[f"{tag}Best"] = tex(summ["best_model"])
        best_curve = RESULTS / name / "figures" / f"train_{summ['best_model']}_results.png"
        if best_curve.exists():
            shutil.copy(best_curve, FIG / f"{name}_train_best_results.png")
        for k in ("P", "R", "F1", "mAP50", "mAP50_95"):
            M[f"{tag}Test{KN[k]}"] = num(t[k])
        pc = load(name, "test_metrics_per_class.csv")
        rows = [[VI.get(r.lop, r.lop), num(r.P), num(r.R), num(r.F1), num(r.mAP50), num(r.mAP50_95)] for r in pc.itertuples()]
        rows.append([r"\textbf{Trung bình}", num(t["P"]), num(t["R"]), num(t["F1"]), num(t["mAP50"]), num(t["mAP50_95"])])
        parts.append(table(["Lớp", "P", "R", "F1", "mAP50", "mAP50-95"], rows,
                           f"Kết quả trên tập test của model \\texttt{{{tex(summ['best_model'])}}}, dataset \\texttt{{{tex(name)}}}",
                           f"tab:test-{name}"))
        il = summ.get("image_level") or {}
        if "at_val_threshold" in il:
            M[f"{tag}AUC"] = num(il["ROC_AUC"])
            M[f"{tag}PRAUC"] = num(il["PR_AUC"])
            M[f"{tag}Thr"] = num(il["val_threshold"], 2)
            M[f"{tag}NTest"] = il["n_test"]
            M[f"{tag}NDefect"] = il["n_defect"]
            rows = []
            for lab, k in [("Ngưỡng tối đa F1 trên val", "at_val_threshold"), ("Ngưỡng mặc định 0,25", "at_default_0_25")]:
                a = il[k]
                lo, hi = a["recall_ci"]
                rows.append([lab, num(a["threshold"], 2), pct(a["precision"]), f"{pct(a['recall'])} [{pct(lo)}; {pct(hi)}]",
                             pct(a["specificity"]), num(a["F1"]), a["TP"], a["FP"], a["FN"], a["TN"]])
            a = il["at_val_threshold"]
            M[f"{tag}ImgRecall"] = pct(a["recall"])
            M[f"{tag}ImgPrecision"] = pct(a["precision"])
            M[f"{tag}ImgFOne"] = num(a["F1"])
            M[f"{tag}ImgFN"] = a["FN"]
            M[f"{tag}ImgFP"] = a["FP"]
            parts.append(table(["Cách chọn ngưỡng", "Ngưỡng", r"Precision (\%)", r"Recall (\%) [CI 95\%]",
                                r"Specificity (\%)", "F1", "TP", "FP", "FN", "TN"], rows,
                               "Đánh giá mức ảnh trên test: ảnh có chai lỗi hay không", f"tab:img-{name}",
                               align="lrrrrrrrrr"))
        elif "accuracy" in il:
            lo, hi = il["accuracy_ci"]
            M[f"{tag}ImgAcc"] = pct(il["accuracy"])
            M[f"{tag}ImgAccCI"] = f"{pct(lo)}--{pct(hi)}"
            M[f"{tag}ImgN"] = il["n_images"]
            M[f"{tag}ImgMissed"] = il["missed"]
        g = summ.get("gold")
        if g:
            for k in ("P", "R", "mAP50", "mAP50_95"):
                M[f"{tag}Gold{KN[k]}"] = num(g[k])
            gil = summ.get("gold_image_level") or {}
            if gil:
                lo, hi = gil["accuracy_ci"]
                M[f"{tag}GoldImgAcc"] = pct(gil["accuracy"])
                M[f"{tag}GoldImgAccCI"] = f"{pct(lo)}--{pct(hi)}"
                M[f"{tag}GoldImgN"] = gil["n_images"]
        sp = summ.get("speed") or []
        rows = [[tex(s["device"]), num(s["mean_ms"], 1), num(s["p95_ms"], 1), num(s["fps"], 1)] for s in sp]
        for s in sp:
            dev = "Cpu" if s["device"] == "CPU" else "Gpu"
            M[f"{tag}{dev}Ms"] = num(s["mean_ms"], 1)
            M[f"{tag}{dev}Fps"] = num(s["fps"], 1)
        if rows:
            parts.append(table(["Thiết bị", "Trung bình (ms)", "p95 (ms)", "FPS"], rows,
                               f"Thời gian suy luận một ảnh (batch 1, gồm tiền và hậu xử lý), model \\texttt{{{tex(name)}}}",
                               f"tab:speed-{name}"))

    # So sánh chia theo frame (rò rỉ) và chia theo video
    rows = []
    for name, lab in [("defect_frame", "Theo frame"), ("defect", "Theo video")]:
        q, summ = load(name, "data_quality.json"), load(name, "summary.json")
        if not q or not summ:
            continue
        il, t = summ["image_level"], summ["test"]
        a = il["at_val_threshold"]
        clips = q.get("split_clips", {}).get("test")
        rows.append([lab, " / ".join(str(q["split_images"][k]) for k in ("train", "val", "test")),
                     clips if clips is not None else "17 (lẫn)", num(t["mAP50"]), num(t["mAP50_95"]), num(il["ROC_AUC"]),
                     pct(a["recall"]), pct(a["specificity"])])
    if len(rows) == 2:
        parts.append(table(["Cách chia", "Ảnh train / val / test", "Video trong test", "mAP50", "mAP50-95", "ROC-AUC",
                            r"Recall (\%)", r"Specificity (\%)"], rows,
                           "Cùng mô hình, cùng dữ liệu, hai cách chia tập. Chia theo frame để frame của cùng video nằm ở cả train và test",
                           "tab:leak", align="lrrrrrrr"))
    pcl = load("defect", "per_clip.csv")
    if pcl is not None:
        rows = [[r.unit, VI.get(r.label, r.label), r.frames, num(r.mean_score, 2), pct(r.flagged_val_thr), pct(r.flagged_0_25)]
                for r in pcl.itertuples()]
        parts.append(table(["Video", "Nhãn", "Số frame", "Điểm lỗi TB", r"\% frame báo lỗi (ngưỡng val)",
                            r"\% frame báo lỗi (0,25)"], rows, "Kết quả theo từng video trong tập test", "tab:perclip"))

    # Đánh giá theo khía cạnh ảnh (tools/image_analysis.py)
    feat_vi = [("brightness", "Độ sáng (kênh V, 0--255)", 1), ("contrast", "Độ tương phản (độ lệch chuẩn mức xám)", 1),
               ("sharpness", "Độ nét (log10 phương sai Laplacian)", 2), ("saturation", "Độ bão hoà (kênh S, 0--255)", 1),
               ("box_area", "Diện tích hộp / diện tích ảnh (%)", 1)]
    st = {n: load(n, "image_stats_summary.csv") for n in ("brand", "defect")}
    if all(v is not None for v in st.values()):
        rows = []
        for col, lab, d in feat_vi:
            cells = []
            for n in ("brand", "defect"):
                t = st[n].set_index("split")
                for s in ("train", "test"):
                    v = t.loc[s, col]
                    cells.append(pct(v, d) if col == "box_area" else num(v, d))
            rows.append([lab, *cells])
        parts.append(table(["Đặc trưng (trung vị)", "brand train", "brand test", "defect train", "defect test"], rows,
                           "Đặc điểm ảnh của tập train và test. Độ sáng, tương phản, độ nét tính trên vùng ảnh không phải viền đen",
                           "tab:imgstats", align="lrrrr"))
    for name, tag in [("brand", "Brand"), ("defect", "Defect")]:
        rb = load(name, "robustness.csv")
        if rb is None:
            continue
        base = rb[rb.key == "goc"].iloc[0]
        extra = "recall" in rb
        rows = []
        for r in rb.itertuples():
            row = [r.perturbation, num(r.P), num(r.R), num(r.mAP50), f"{num(r.mAP50_95)}",
                   ("--" if r.key == "goc" else f"{100 * (r.mAP50 - base.mAP50):+.1f}".replace(".", ",").replace("-0,0", "0,0")), pct(r.image_acc)]
            if extra:
                row += [pct(r.recall), pct(r.specificity)]
            rows.append(row)
        head = ["Biến đổi ảnh test", "P", "R", "mAP50", "mAP50-95", r"$\Delta$mAP50 (điểm \%)",
                r"Đúng mức ảnh (\%)"] + ([r"Recall ảnh lỗi (\%)", r"Specificity (\%)"] if extra else [])
        parts.append(table(head, rows, f"Độ bền của model \\texttt{{{tex(name)}}} khi biến đổi ảnh test", f"tab:robust-{name}"))
        worst = rb[rb.key != "goc"].sort_values("mAP50").iloc[0]
        M[f"{tag}RobBase"] = num(base.mAP50)
        M[f"{tag}RobWorst"] = tex(worst.perturbation)
        M[f"{tag}RobWorstMap"] = num(worst.mAP50)
        M[f"{tag}RobWorstAcc"] = pct(worst.image_acc)
        cond = load(name, "recall_by_condition.csv")
        if cond is not None:
            gv = {"area": "Kích thước vật thể", "brightness": "Độ sáng", "contrast": "Độ tương phản", "sharpness": "Độ nét"}
            rows = [[gv[r.group], r.bin, str(r.range).replace(".", ","), r.n, f"{pct(r.rate)} [{pct(r.ci_lo)}; {pct(r.ci_hi)}]"]
                    for r in cond.itertuples() if r.n]
            parts.append(table(["Nhóm", "Mức", "Khoảng giá trị", "Số hộp", r"Recall (\%) [CI 95\%]"], rows,
                               f"Recall theo hộp (IoU $\\geq$ 0,5, conf $\\geq$ 0,25) chia theo điều kiện ảnh, model \\texttt{{{tex(name)}}}",
                               f"tab:cond-{name}", align="llrrr"))
        eg = load(name, "error_gallery.json")
        if eg:
            M[f"{tag}ErrN"] = eg["n_wrong"]
            M[f"{tag}ErrOf"] = eg["n_images"]

    agr = load("brand", "label_agreement.json")
    if agr:
        M["AgrImages"] = agr["images"]
        M["AgrGoldBoxes"] = agr["gold_boxes"]
        M["AgrOrigBoxes"] = agr["orig_boxes"]
        M["AgrMatched"] = agr["matched_iou50"]
        M["AgrClassRate"] = pct(agr["class_agree_rate"])
        M["AgrIoU"] = num(agr["mean_iou_matched"]) if agr["mean_iou_matched"] is not None else "--"
        M["AgrGoldOnly"] = agr["gold_only_boxes"]
        M["AgrOrigOnly"] = agr["orig_only_boxes"]
        M["AgrIdentical"] = agr["images_identical"]
    (GEN / "numbers.tex").write_text(macros(M), encoding="utf-8")
    (GEN / "tables.tex").write_text("\n".join(parts), encoding="utf-8")
    for p in parts:
        lab = p.split(r"\label{")[1].split("}")[0]
        (GEN / f"{lab.replace(':', '_')}.tex").write_text(p, encoding="utf-8")
    print(f"{len(M)} macro, {len(parts)} bảng -> {GEN}")


if __name__ == "__main__":
    main()
