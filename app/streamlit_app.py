"""Demo QC bao bì: ảnh, video, chụp từ camera.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline import QCPipeline  # noqa: E402

st.set_page_config(page_title="QC bao bì sản phẩm Việt Nam", layout="wide")


@st.cache_resource
def load_pipeline(brand_conf, defect_thr):
    return QCPipeline(brand_conf=brand_conf, defect_thr=defect_thr)


def to_rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def badge(status):
    color = {"PASS": "green", "FAIL": "red", "REVIEW": "orange"}[status]
    return f":{color}[**{status}**]"


st.title("Hệ thống Camera AI kiểm tra lỗi bao bì sản phẩm")
st.caption("Tầng 1: nhận sản phẩm hãng Việt Nam. Tầng 2: lỗi chai (nắp lỏng, mất nắp, thiếu nước, thiếu nhãn). "
           "Kết luận PASS / FAIL / REVIEW.")

with st.sidebar:
    st.header("Cấu hình")
    default_thr = QCPipeline._val_threshold()
    defect_thr = st.slider("Ngưỡng lỗi", 0.05, 0.95, float(round(default_thr, 2)), 0.01,
                           help=f"Mặc định {default_thr:.2f}: ngưỡng tối đa F1 trên tập val")
    brand_conf = st.slider("Ngưỡng nhận sản phẩm", 0.1, 0.9, 0.5, 0.05)
    pipe = load_pipeline(brand_conf, defect_thr)
    options = ["(không kiểm tra)"] + pipe.product_names
    expected = st.selectbox("Sản phẩm kì vọng trên dây chuyền", options)
    expected = None if expected == options[0] else expected
    st.caption(f"Model brand: {'có' if pipe.brand else 'không'} · Model defect: {'có' if pipe.defect else 'không'}")

tab_img, tab_vid, tab_cam = st.tabs(["Ảnh", "Video", "Chụp từ camera"])

with tab_img:
    files = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png", "bmp", "webp"], accept_multiple_files=True)
    rows = []
    for f in files or []:
        bgr = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
        res = pipe.run(bgr, expected)
        c1, c2 = st.columns([3, 2])
        c1.image(to_rgb(pipe.draw(bgr, res)), use_container_width=True)
        c2.markdown(f"### {f.name}\n{badge(res.status)} · {res.ms:.0f} ms")
        c2.write("Lý do: " + ("; ".join(res.reasons) or "không có"))
        c2.dataframe(pd.DataFrame([dict(model=d.model, lớp=d.name, conf=round(d.conf, 3)) for d in res.detections]),
                     hide_index=True, use_container_width=True)
        rows.append(dict(ảnh=f.name, kết_luận=res.status, sản_phẩm=", ".join(res.products),
                         lỗi=", ".join(res.defects), lý_do="; ".join(res.reasons), ms=round(res.ms)))
    if len(rows) > 1:
        st.subheader("Tổng hợp")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with tab_vid:
    vf = st.file_uploader("Chọn video", type=["mp4", "avi", "mov", "mkv"])
    step = st.number_input("Xử lý 1 trên mỗi N frame", 1, 10, 2)
    if vf and st.button("Chạy video"):
        tmp = Path(tempfile.mkdtemp()) / vf.name
        tmp.write_bytes(vf.read())
        cap = cv2.VideoCapture(str(tmp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        out_path = tmp.with_name("qc_" + tmp.stem + ".mp4")
        writer, frame_box, bar = None, st.empty(), st.progress(0.0)
        log, i, t0 = [], 0, time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if (i - 1) % step:
                continue
            res = pipe.run(frame, expected)
            vis = pipe.draw(frame, res)
            if writer is None:
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
            frame_box.image(to_rgb(vis), use_container_width=True)
            bar.progress(min(i / total, 1.0))
            log.append(dict(frame=i, kết_luận=res.status, sản_phẩm=", ".join(res.products), lỗi=", ".join(res.defects)))
        cap.release()
        if writer:
            writer.release()
        df = pd.DataFrame(log)
        st.success(f"Đã xử lý {len(df)} frame trong {time.time() - t0:.1f} s")
        if len(df):
            st.bar_chart(df.kết_luận.value_counts())
            st.dataframe(df, hide_index=True, use_container_width=True)
            st.download_button("Tải video kết quả", out_path.read_bytes(), file_name=out_path.name)

with tab_cam:
    st.caption("Chụp một ảnh từ webcam. Chế độ real-time liên tục: chạy `python script/realtime_vn_qc.py`.")
    shot = st.camera_input("Chụp sản phẩm")
    if shot:
        bgr = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        res = pipe.run(bgr, expected)
        st.image(to_rgb(pipe.draw(bgr, res)), use_container_width=True)
        st.markdown(f"{badge(res.status)} · " + ("; ".join(res.reasons) or "không có lỗi"))
