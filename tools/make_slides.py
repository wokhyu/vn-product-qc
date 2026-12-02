"""Sinh slide HTML từ results/ rồi in ra slides/slides.pdf bằng Edge headless.

    python tools/make_slides.py
"""
from __future__ import annotations

import html
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from common import RESULTS, ROOT

SL = ROOT / "slides"
ASSETS = SL / "assets"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
VI = {"losse_cap": "nắp lỏng", "no_cap": "mất nắp", "underfilled": "thiếu nước", "miss_label": "thiếu nhãn", "bottle": "chai"}


def j(name, f):
    p = RESULTS / name / f
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def csv(name, f):
    p = RESULTS / name / f
    return pd.read_csv(p) if p.exists() else None


def n(x, d=3):
    return f"{float(x):.{d}f}".replace(".", ",")


def pct(x, d=1):
    return f"{100 * float(x):.{d}f}%".replace(".", ",")


def asset(src: Path | None, name: str):
    if src and src.exists():
        shutil.copy(src, ASSETS / name)
        return f"assets/{name}"
    return None


def img(src, cls="fig"):
    return f'<img class="{cls}" src="{src}">' if src else '<div class="ph">Hình sẽ cập nhật</div>'


def tbl(header, rows, cls=""):
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in header)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def slide(title, body, kicker="", cls=""):
    k = f'<div class="kicker">{kicker}</div>' if kicker else ""
    return f'<section class="slide {cls}">{k}<h2>{title}</h2><div class="body">{body}</div><div class="foot">QC bao bì sản phẩm Việt Nam</div></section>'


CSS = """
@page { size: 1280px 720px; margin: 0 }
* { box-sizing: border-box }
body { margin: 0; font-family: 'Segoe UI', Arial, sans-serif; color: #1d1d1b; background: #fff }
.slide { width: 1280px; height: 720px; padding: 56px 72px 48px; position: relative; page-break-after: always; overflow: hidden }
.slide h2 { font-size: 36px; margin: 0 0 22px; font-weight: 650; letter-spacing: -0.3px; line-height: 1.2 }
.kicker { color: #2a78d6; font-size: 16px; font-weight: 600; text-transform: uppercase; letter-spacing: 1.2px; margin-bottom: 8px }
.body { font-size: 24px; line-height: 1.5 }
.foot { position: absolute; bottom: 20px; left: 72px; right: 72px; font-size: 13px; color: #8a8984; border-top: 1px solid #e6e5e0; padding-top: 8px }
ul { margin: 0; padding-left: 26px } li { margin: 6px 0 }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 36px; align-items: start }
.cols.wide-left { grid-template-columns: 1.25fr 1fr } .cols.wide-right { grid-template-columns: 1fr 1.3fr }
.fig { max-width: 100%; max-height: 470px; display: block; margin: 0 auto; border: 1px solid #e6e5e0; border-radius: 6px }
.fig.short { max-height: 380px }
table { border-collapse: collapse; width: 100%; font-size: 17px }
th { text-align: left; border-bottom: 2px solid #1d1d1b; padding: 6px 8px; font-weight: 600 }
td { border-bottom: 1px solid #e6e5e0; padding: 5px 8px } td:not(:first-child), th:not(:first-child) { text-align: right }
table.small { font-size: 15px } table.text td, table.text th { text-align: left !important } table.small td, table.small th { padding: 3px 7px }
.stats { display: flex; gap: 22px; margin: 6px 0 18px } .stat { flex: 1; background: #f4f6fa; border-radius: 10px; padding: 16px 20px }
.stat b { display: block; font-size: 38px; color: #2a78d6; line-height: 1.1 } .stat span { font-size: 16px; color: #52514e }
.note { font-size: 17px; color: #52514e; margin-top: 12px }
.ph { height: 300px; display: flex; align-items: center; justify-content: center; background: #f4f6fa; color: #8a8984; border-radius: 8px }
.pipe { display: flex; align-items: center; gap: 14px; margin: 10px 0 26px } .pipe div.n { flex: 1; border: 2px solid #c9c8c3; border-radius: 10px; padding: 14px; text-align: center; font-size: 19px }
.pipe .a { font-size: 28px; color: #8a8984 } .pipe .b1 { border-color: #2a78d6 } .pipe .b2 { border-color: #eb6834 } .pipe .b3 { border-color: #1baf7a }
.cover { background: #12233d; color: #fff; display: flex; flex-direction: column; justify-content: center }
.cover h1 { font-size: 50px; margin: 0 0 16px; line-height: 1.15 } .cover .sub { font-size: 24px; color: #b9c9e3 } .cover .team { margin-top: 48px; font-size: 20px; color: #dfe7f3; line-height: 1.6 }
.cover .foot { display: none }
.pass { color: #22a046; font-weight: 700 } .fail { color: #dc2828; font-weight: 700 } .review { color: #eb9f14; font-weight: 700 }
"""


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    bcard, dcard = j("brand", "data_card.json"), j("defect", "data_card.json")
    bq, dq = j("brand", "data_quality.json"), j("defect", "data_quality.json")
    bs, ds = j("brand", "summary.json"), j("defect", "summary.json")
    agr = j("brand", "label_agreement.json")
    S = []

    S.append('<section class="slide cover"><div class="kicker" style="color:#8fb6ee">Đề tài môn Thị giác máy tính</div>'
             '<h1>Hệ thống Camera AI phát hiện và<br>kiểm tra lỗi bao bì sản phẩm</h1>'
             '<div class="sub">Thử nghiệm trên sản phẩm của các hãng phổ biến tại Việt Nam</div>'
             '<div class="team">Lê Nguyễn Tố Uyên · Lê Trang Thu · Lê Thị Hồng Vân · Nguyễn Quốc Hiệu</div></section>')

    S.append(slide("Kiểm tra từng sản phẩm, trả lời hai câu hỏi rồi kết luận", """
<div class="pipe"><div class="n">Ảnh / video / webcam</div><div class="a">→</div>
<div class="n b1"><b>Đúng sản phẩm?</b><br>12 sản phẩm VN</div><div class="a">→</div>
<div class="n b2"><b>Bao bì có lỗi?</b><br>nắp, nước, nhãn</div><div class="a">→</div>
<div class="n b3"><span class="pass">PASS</span> / <span class="fail">FAIL</span> / <span class="review">REVIEW</span><br>kèm lý do</div></div>
<ul><li><b>Đầu vào:</b> ảnh, video hoặc luồng camera chứa sản phẩm.</li>
<li><b>Đầu ra:</b> hộp và tên sản phẩm, hộp và loại lỗi, kết luận kèm lý do.</li>
<li><span class="review">REVIEW</span> khi không đủ chắc chắn: không thấy sản phẩm, hoặc điểm lỗi sát ngưỡng.</li>
<li>Yêu cầu: repo có sẵn, dữ liệu hãng VN, gán nhãn thủ công, finetune, đánh giá, demo ≥ 2 trong 3 chế độ.</li></ul>""",
                   "Bài toán"))

    S.append(slide("Không repo nào đủ yêu cầu; chọn Ron 88 vì quy trình giống nhất", tbl(
        ["Repo", "Có", "Thiếu"],
        [["<b>jihadakbr/water-bottle-quality-inspection</b>", "tự gán nhãn CVAT, YOLOv8s, camera real-time, 2 tầng đúng hãng + lỗi", "chai Ron 88 (Indonesia), không license"],
         ["thao-nguyenthithu/BottleDefectDetection", "nhóm VN, YOLO11s, demo ảnh + video", "không camera, không tự gán nhãn"],
         ["DhanyaSri1940/Package-Defect-Detection-YOLO", "MIT, YOLO11, FastAPI + React", "chỉ ảnh, không dữ liệu VN"],
         ["thong31082006/kiem-tra-loi-san-pham", "nhóm VN, giao diện web", "HOG + SVM, không finetune CNN"]], "text") +
        '<p class="note">Giữ: luật 2 tầng (sai hãng → loại), cộng dồn 5 frame, log CSV, Arduino, dashboard. '
        'Thay: dữ liệu hãng VN, YOLO11, 2 model riêng, chia tập chống rò rỉ, gold test, demo ảnh/video. Ghi nguồn, không phát hành lại.</p>',
        "Repo nền"))

    if bcard and dcard and bq and dq:
        s_img = asset(RESULTS / "brand" / "figures" / "samples_raw.jpg", "brand_samples.jpg")
        rows = [["Nguồn", f"{bcard['workspace']}/<br>{bcard['project']} v{bcard['version']}", f"{dcard['workspace']}/<br>{dcard['project']} v{dcard['version']}"],
                ["License", bcard.get("license") or "-", dcard.get("license") or "không ghi"],
                ["Lớp", f"{len(bcard['classes'])} sản phẩm", "chai + 4 lỗi"],
                ["Ảnh gốc", bq["groups"], dq["groups"]],
                ["Train / val / test", " / ".join(str(bq["split_images"][s]) for s in ("train", "val", "test")),
                 " / ".join(str(dq["split_images"][s]) for s in ("train", "val", "test"))]]
        S.append(slide("Hai dataset ảnh thật do nhóm Việt Nam thu thập", f"""
<div class="cols wide-right"><div>{tbl(["", "brand", "defect"], rows, "small")}
<p class="note">Bia Sài Gòn, 333, Coca-Cola, Pepsi, Mirinda, Sting, Red Bull, Vinamilk, TH true MILK, Chocopie, trà bí đao.
Hai bộ nhãn khác nhau nên train 2 model, không gộp.</p></div>
<div>{img(s_img)}</div></div>""", "Dữ liệu"))

        dist = asset(RESULTS / "brand" / "figures" / "class_distribution.png", "brand_dist.png")
        S.append(slide("Chia 70/15/15 theo ảnh gốc để bản augment không lọt sang test", f"""
<div class="cols wide-left"><div>{img(dist, 'fig short')}</div>
<div><ul><li>Gom nhóm: cùng tên gốc (bỏ <code>.rf.hash</code>) hoặc trùng MD5.</li>
<li><code>StratifiedGroupKFold</code>: mỗi nhóm nằm trọn một tập, giữ tỉ lệ lớp.</li>
<li>Mỗi nhóm giữ 1 ảnh: bỏ {bq['dropped_duplicates']} bản sao (brand), {dq['dropped_duplicates']} bản sao (defect).</li>
<li>Kiểm tra lại: 0 nhóm, 0 MD5 nằm ở 2 tập.</li>
<li>Bài học giữa kì: chia theo ảnh làm metric cao giả.</li></ul></div></div>""", "Dữ liệu"))

    gold_rows = ""
    if agr:
        gold_rows = f"""<div class="stats"><div class="stat"><b>{agr['images']}</b><span>ảnh gán lại từ đầu</span></div>
<div class="stat"><b>{agr['gold_boxes']}</b><span>hộp nhóm vẽ (gốc: {agr['orig_boxes']})</span></div>
<div class="stat"><b>{pct(agr['class_agree_rate'])}</b><span>hộp khớp đúng lớp</span></div>
<div class="stat"><b>{n(agr['mean_iou_matched'], 2)}</b><span>IoU trung bình</span></div></div>
<p class="note">{agr['gold_only_boxes']} hộp nhóm vẽ mà nhãn gốc thiếu, {agr['orig_only_boxes']} hộp nhãn gốc có mà nhóm không vẽ. {agr['images_identical']} ảnh khớp hoàn toàn.</p>"""
    S.append(slide("Gán nhãn thủ công: nhóm vẽ lại 100 ảnh test làm gold test", f"""
<ul><li>Xuất ảnh <b>không kèm nhãn gốc</b> (g001–g100), chọn xoay vòng theo lớp.</li>
<li>Roboflow Annotate, 12 lớp; mỗi người 25 ảnh, soát chéo 10 ảnh của bạn.</li>
<li>So với nhãn gốc: ghép hộp IoU ≥ 0,5, đếm khớp lớp; đánh giá model trên nhãn đã kiểm chứng.</li></ul>
{gold_rows or '<p class="note">Kết quả so khớp: đang cập nhật.</p>'}""", "Gán nhãn"))

    S.append(slide("YOLO11 finetune từ COCO, luật quyết định dùng lại từ giữa kì", """
<div class="cols"><div><ul><li>YOLO11: backbone C3k2, neck FPN/PAN, head không anchor, 3 tỉ lệ.</li>
<li>Ảnh 640, batch 8, giới hạn thời gian 0,3–0,6 giờ, early stop 10.</li>
<li>Chọn model trên <b>val</b> theo mAP50-95, báo cáo trên <b>test</b>.</li></ul></div>
<div><ul><li>Không thấy sản phẩm → <span class="review">REVIEW</span></li>
<li>Khác SKU kì vọng → <span class="fail">FAIL</span> sai sản phẩm</li>
<li>Điểm lỗi ≥ τ → <span class="fail">FAIL</span>; sát ngưỡng → <span class="review">REVIEW</span></li>
<li>Thiếu nhãn → <span class="fail">FAIL</span>; còn lại <span class="pass">PASS</span></li>
<li>τ chọn trên val (tối đa F1); camera cộng dồn 5 frame.</li></ul></div></div>""", "Phương pháp"))

    fs, fq, cq = j("defect_frame", "summary.json"), j("defect_frame", "data_quality.json"), dq
    if fs and ds and fq and cq:
        rows = []
        for lab, s_, q_ in [("Theo frame (rò rỉ)", fs, fq), ("Theo video", ds, cq)]:
            a = s_["image_level"]["at_val_threshold"]
            rows.append([lab, " / ".join(str(q_["split_images"][k]) for k in ("train", "val", "test")),
                         q_.get("split_clips", {}).get("test", "17 (lẫn)"), n(s_["test"]["mAP50"]), n(s_["test"]["mAP50_95"]),
                         n(s_["image_level"]["ROC_AUC"]), pct(a["recall"]), pct(a["specificity"])])
        sc = csv("defect", "image_level_scores.csv")
        thr_old = fs["image_level"]["val_threshold"]
        nocap = pct((sc[sc.strat == "no_cap"].score >= thr_old).mean(), 0) if sc is not None and "strat" in sc else "?"
        S.append(slide("Frame cùng video lọt sang test: hộp khớp cao giả, ngưỡng sai", f"""
<ul><li>Dataset lỗi chai: {cq.get('clips_total')} video cắt thành {sum(c['frames'] for c in cq['clip_label_split'])} frame + {cq['groups'] - sum(c['frames'] for c in cq['clip_label_split'])} ảnh tĩnh. Chia theo frame: cả 17 video nằm ở cả train và test.</li>
<li>Chia lại theo video: mỗi nhãn 1 video test, 1 video val (nếu có ≥ 3 video), còn lại train.</li></ul>
{tbl(["Cách chia", "Ảnh train/val/test", "Video test", "mAP50", "mAP50-95", "ROC-AUC", "Recall", "Specificity"], rows, "small")}
<ul style="margin-top:14px"><li>Phân loại ảnh lỗi vẫn đúng; rò rỉ làm <b>mAP50-95</b> cao giả (hộp khớp sát vì đã thấy frame gần trùng).</li>
<li>Trên video mới, điểm lỗi thấp hơn: ngưỡng {n(thr_old, 2)} chọn từ cách chia cũ chỉ bắt <b>{nocap}</b> frame mất nắp. Ngưỡng chọn lại trên val: {n(ds['image_level']['val_threshold'], 2)}.</li></ul>""",
                       "Phát hiện khi đánh giá"))

    for name, title_fn in [("brand", None), ("defect", None)]:
        summ = ds if name == "defect" else bs
        if not summ:
            continue
        t = summ["test"]
        pc = csv(name, "test_metrics_per_class.csv")
        sel = csv(name, "model_selection_val.csv")
        rows = [[VI.get(r.lop, r.lop), n(r.P, 2), n(r.R, 2), n(r.mAP50, 2), n(r.mAP50_95, 2)] for r in pc.itertuples()]
        rows.append(["<b>Trung bình</b>", f"<b>{n(t['P'], 2)}</b>", f"<b>{n(t['R'], 2)}</b>", f"<b>{n(t['mAP50'], 2)}</b>", f"<b>{n(t['mAP50_95'], 2)}</b>"])
        cm = asset(RESULTS / name / "figures" / "test_confusion_matrix_normalized.png", f"{name}_cm.png")
        il = summ.get("image_level") or {}
        if name == "brand":
            lo, hi = il.get("accuracy_ci", (0, 0))
            head = f"Nhận đúng sản phẩm: mAP50 {n(t['mAP50'], 2)} trên test, {pct(il.get('accuracy', 0))} ảnh đúng lớp"
            extra = (f'<p class="note">Mức ảnh (ảnh có 1 loại sản phẩm, n = {il.get("n_images")}): lớp tin cậy nhất đúng '
                     f'{pct(il.get("accuracy", 0))} [CI 95% {pct(lo)}–{pct(hi)}], {il.get("missed")} ảnh không thấy sản phẩm. '
                     f'Model chọn: {summ["best_model"]}.</p>')
        else:
            a = il.get("at_val_threshold", {})
            lo, hi = a.get("recall_ci", (0, 0))
            head = f"Lỗi chai: bắt {pct(a.get('recall', 0))} ảnh lỗi ở ngưỡng chọn trên val"
            extra = (f'<p class="note">Mức ảnh, test n = {il.get("n_test")} ({il.get("n_defect")} ảnh lỗi), τ = {n(il.get("val_threshold", 0), 2)}: '
                     f'Recall {pct(a.get("recall", 0))} [CI {pct(lo)}–{pct(hi)}], Precision {pct(a.get("precision", 0))}, '
                     f'F1 {n(a.get("F1", 0), 3)}, ROC-AUC {n(il.get("ROC_AUC", 0), 3)}. FN = {a.get("FN")}, FP = {a.get("FP")}. '
                     f'Nhưng test chỉ có 5 video độc lập: 5/5 video đúng, CI 95% 57–100%.</p>')
        sel_txt = ""
        if sel is not None and len(sel) > 1:
            sel_txt = '<p class="note">Val: ' + "; ".join(f"{r.model} mAP50-95 {n(r.mAP50_95, 3)}" for r in sel.itertuples()) + "</p>"
        S.append(slide(head, f"""<div class="cols wide-left"><div>{tbl(["Lớp", "P", "R", "mAP50", "mAP50-95"], rows, "small")}{sel_txt}</div>
<div>{img(cm, 'fig short')}</div></div>{extra}""", "Kết quả: " + name))
        if name == "defect":
            cur = asset(RESULTS / "defect" / "figures" / "image_level_curves.png", "defect_curves.png")
            if cur:
                S.append(slide("Điểm lỗi mức ảnh tách khá rõ ảnh lỗi và ảnh tốt", img(cur), "Kết quả: defect"))

    if bs and bs.get("gold"):
        g, t = bs["gold"], bs["test"]
        gil = bs.get("gold_image_level") or {}
        S.append(slide("Trên nhãn nhóm tự gán, model vẫn giữ được độ chính xác", tbl(
            ["Tập đánh giá", "P", "R", "mAP50", "mAP50-95", "Ảnh đúng lớp"],
            [["Test, nhãn gốc", n(t["P"]), n(t["R"]), n(t["mAP50"]), n(t["mAP50_95"]), pct(bs["image_level"]["accuracy"])],
             ["Gold test, nhãn nhóm", n(g["P"]), n(g["R"]), n(g["mAP50"]), n(g["mAP50_95"]), pct(gil.get("accuracy", 0)) if gil else "-"]]) +
            '<p class="note">Gold test là tập con 100 ảnh của test, nên hai dòng không độc lập; chênh lệch phản ánh khác biệt nhãn.</p>',
            "Kết quả: gold test"))

    # Đánh giá theo khía cạnh ảnh
    cond_fig = asset(RESULTS / "brand" / "figures" / "recall_by_condition.png", "brand_cond.png")
    hits = csv("brand", "box_hits_test.csv")
    if cond_fig and hits is not None:
        hits["big"] = hits.area >= 0.1
        q = hits.sharpness.quantile([1 / 3, 2 / 3]).tolist()
        hits["sharp"] = pd.cut(hits.sharpness, [-1e9, *q, 1e9], labels=["mờ", "trung bình", "nét"])
        tab = hits.groupby(["sharp", "big"], observed=True).hit.agg(["mean", "size"])
        rows = [[lv, f"{pct(tab.loc[(lv, False), 'mean'], 0)} (n={tab.loc[(lv, False), 'size']})",
                 f"{pct(tab.loc[(lv, True), 'mean'], 0)} (n={tab.loc[(lv, True), 'size']})"] for lv in ("mờ", "trung bình", "nét")]
        S.append(slide("Vật nhỏ là điểm yếu chính, không phải ảnh tối hay mờ", f"""
{img(cond_fig, 'fig')}
<div class="cols wide-right" style="margin-top:14px"><p class="note" style="margin:0">Ảnh “nét” lại có Recall thấp hơn ảnh “mờ” vì ảnh nét
thường là ảnh kệ hàng, quảng cáo với nhiều sản phẩm nhỏ. Tách theo kích thước thì hiệu ứng độ nét gần như biến mất với vật lớn.</p>
{tbl(["Độ nét", "Vật < 10% ảnh", "Vật ≥ 10% ảnh"], rows, "small")}</div>""", "Đánh giá theo ảnh"))

    rb_b, rb_d = csv("brand", "robustness.csv"), csv("defect", "robustness.csv")
    rob_fig = asset(RESULTS / "brand" / "figures" / "robustness.png", "brand_robust.png")
    if rb_b is not None and rob_fig:
        short = {"goc": "Ảnh gốc", "toi": "Thiếu sáng (γ 2,5)", "choi": "Chói (γ 0,4)", "mo": "Mờ Gaussian (σ 3)",
                 "chuyendong": "Mờ chuyển động 15 px", "nhieu": "Nhiễu Gaussian (σ 20)", "jpeg": "JPEG chất lượng 10",
                 "phangiai": "Độ phân giải 1/4"}
        rows = []
        for r in rb_b.itertuples():
            d = rb_d[rb_d.key == r.key].iloc[0] if rb_d is not None and (rb_d.key == r.key).any() else None
            bad = lambda v, lim: f"<b style='color:#dc2828'>{v}</b>" if lim else v  # noqa: E731
            rows.append([short.get(r.key, r.perturbation), bad(n(r.mAP50, 2), r.mAP50 < 0.75), pct(r.image_acc, 0),
                         bad(n(d.mAP50, 2), d.mAP50 < 0.8) if d is not None else "-",
                         bad(pct(d.recall, 0), d.recall < 0.8) if d is not None else "-",
                         pct(d.specificity, 0) if d is not None else "-"])
        strip = asset(RESULTS / "defect" / "figures" / "robustness.png", "defect_robust.png")
        S.append(slide("Mờ và nhiễu làm model giảm mạnh nhất", f"""
<div class="cols" style="grid-template-columns: 1.75fr 1fr; gap: 28px"><div>{tbl(["Biến đổi ảnh test", "brand mAP50", "brand đúng ảnh", "defect mAP50", "defect Recall", "defect Spec."], rows, "small")}</div>
<div><ul style="font-size:19px"><li>Ánh sáng: ảnh hưởng nhỏ (augment HSV đã có).</li>
<li>Tầng 1 sợ <b>mờ chuyển động</b>: logo, chữ bị nhoè.</li>
<li>Tầng 2 sợ <b>nhiễu, mờ</b>: vùng lỗi chỉ ~39×39 px.</li>
<li>Specificity luôn 100%: lỗi là <b>bỏ sót</b>, không báo nhầm.</li>
<li>Train không có augment mờ/nhiễu/nén. Cần đủ sáng, màn trập nhanh, camera gần.</li></ul></div></div>""",
                       "Đánh giá theo ảnh"))

    gal = asset(RESULTS / "brand" / "figures" / "error_gallery.jpg", "brand_errors.jpg")
    eg = j("brand", "error_gallery.json")
    if gal and eg:
        S.append(slide(f"Xem lại {eg['n_wrong']} ảnh sai: vật nhỏ, ảnh quảng cáo, và nhãn gốc sai", f"""
{img(gal, 'fig short')}
<p class="note">Khung xanh: nhãn gốc. Khung cam: dự đoán. Hai ảnh cuối hàng dưới: nhãn gốc ghi Red Bull và TH true MILK cho lon Sting và lon Red Bull; model đoán đúng.
Đây là lý do cần gán nhãn lại thủ công.</p>""", "Đánh giá theo ảnh"))

    sp_rows = []
    for name, summ in [("brand", bs), ("defect", ds)]:
        for s in (summ or {}).get("speed", []):
            sp_rows.append([name, html.escape(s["device"]), n(s["mean_ms"], 1), n(s["p95_ms"], 1), n(s["fps"], 1)])
    if sp_rows:
        S.append(slide("Đủ nhanh cho camera trên laptop GPU 4 GB", tbl(["Model", "Thiết bị", "ms/ảnh", "p95 (ms)", "FPS"], sp_rows) +
                       '<p class="note">Batch 1, gồm tiền xử lý, suy luận, hậu xử lý. Pipeline chạy cả 2 model mỗi frame.</p>', "Tốc độ"))

    demo = sorted((ROOT / "inference_result" / "snapshots").glob("*_qc.jpg")) if (ROOT / "inference_result" / "snapshots").exists() else []
    demo_imgs = [asset(p, f"demo_{i}.jpg") for i, p in enumerate(demo[:2])]
    app_shot = asset(ROOT / "slides" / "app_screenshot.png", "app.png") if (ROOT / "slides" / "app_screenshot.png").exists() else None
    pred = asset(RESULTS / "brand" / "figures" / "test_val_batch0_pred.jpg", "brand_pred.jpg")
    grid = asset(RESULTS / "demo_grid.jpg", "demo_grid.jpg")
    pics = [p for p in demo_imgs + [app_shot] if p][:2] or [grid or pred]
    S.append(slide("Demo: ảnh, video và camera real-time", f"""
<div class="cols"><div><ul><li><b>Ảnh:</b> Streamlit, upload nhiều ảnh, chọn SKU kì vọng, chỉnh τ.</li>
<li><b>Video:</b> xử lý từng frame, tải video kết quả.</li>
<li><b>Camera:</b> <code>realtime_vn_qc.py</code>, cộng dồn 5 frame, log CSV, dashboard, Arduino tùy chọn.</li></ul></div>
<div>{''.join(img(p, 'fig short') for p in pics[:1])}</div></div>""", "Demo"))
    vid = asset(RESULTS / "demo_video" / "frames.jpg", "demo_video.jpg")
    log = RESULTS / "demo_video" / "log.csv"
    if vid and log.exists():
        lg = pd.read_csv(log)
        rows = [[r.bottle_number, f'<span class="{r.result.lower()}">{r.result}</span>', html.escape(str(r.defects)) if pd.notna(r.defects) else "-"]
                for r in lg.itertuples()]
        S.append(slide("Video mô phỏng băng chuyền: 5 chai, 5 kết luận đúng, ~16 FPS", f"""
{img(vid, 'fig')}
<div class="cols wide-right" style="margin-top:16px"><p class="note" style="margin:0">Ghép 40 frame từ mỗi video test (không dùng khi train),
xen 15 frame trống giữa hai chai. <code>realtime_vn_qc.py --source</code> đếm 5 sản phẩm, ghi log CSV mỗi sản phẩm một dòng.
Phát hiện thêm: tầng 1 gọi chai nước khoáng là “Pepsi 1,5 l”, vì chai này không thuộc 12 lớp.</p>
{tbl(["Chai", "Kết luận", "Lỗi"], rows, "small")}</div>""", "Demo"))

    S.append(slide("Hạn chế và hướng phát triển", """
<ul><li><b>Lệch miền:</b> lỗi chai học từ một loại chai nước; sản phẩm khác (lon, hộp) chưa có dữ liệu lỗi.</li>
<li>Chưa có lớp móp, rách, trầy như đề xuất ban đầu; cần tự chụp và gán nhãn thêm.</li>
<li>Gold test nhỏ (100 ảnh) và là tập con của test.</li>
<li>Lỗi chai: test chỉ có 5 video độc lập; nhạy với mờ chuyển động và nhiễu.</li>
<li>Chưa làm OCR hạn sử dụng; hàm kiểm tra ngày đã có và có test, chờ dữ liệu ảnh ngày.</li>
<li>Tiếp theo: chụp tại dây chuyền thật, gộp nhãn thống nhất, anomaly detection cho lỗi hiếm, OCR NSX/HSD.</li></ul>""",
                   "Thảo luận"))

    S.append('<section class="slide cover"><h1>Cảm ơn thầy cô và các bạn</h1><div class="sub">Hỏi đáp</div></section>')

    page = f'<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>QC bao bì sản phẩm Việt Nam</title><style>{CSS}</style></head><body>{"".join(S)}</body></html>'
    out = SL / "slides.html"
    out.write_text(page, encoding="utf-8")
    pdf = SL / "slides.pdf"
    subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    out.resolve().as_uri()], check=True, timeout=120)
    print(f"{len(S)} slide -> {pdf}")


if __name__ == "__main__":
    main()
