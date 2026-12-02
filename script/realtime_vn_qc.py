"""Kiểm tra QC real-time bằng webcam cho sản phẩm hãng Việt Nam.

Sửa từ script/ron88_defect_production.py (repo jihadakbr/water-bottle-quality-inspection):
giữ cộng dồn kết quả qua nhiều frame, log CSV mỗi sản phẩm, Arduino servo tùy chọn;
đổi sang pipeline hai model (brand + defect), webcam mặc định, kết luận PASS/FAIL/REVIEW.

    python script/realtime_vn_qc.py --cam 0 --expected "Coca-cola 1.5l bottle"
    python script/realtime_vn_qc.py --source clip.mp4         # chạy trên file video

Phím: q thoát, s chụp ảnh (gốc + kết quả), r bật/tắt ghi video.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline import QCPipeline  # noqa: E402

OUT = ROOT / "inference_result"


def open_source(args):
    if args.source:
        return cv2.VideoCapture(args.source)
    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def connect_arduino(port):
    if not port:
        return None
    try:
        import serial

        ard = serial.Serial(port, 9600, timeout=1)
        time.sleep(2)
        print(f"[OK] Arduino {port}")
        return ard
    except Exception as e:  # giữ TEST MODE như script gốc
        print(f"[WARN] {e}. Chạy TEST MODE (không có servo)")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--source", help="file video thay cho webcam")
    ap.add_argument("--expected", help="tên lớp sản phẩm kì vọng (SKU)")
    ap.add_argument("--arduino", help="cổng COM, ví dụ COM7")
    ap.add_argument("--accum", type=int, default=5, help="số frame cộng dồn trước khi kết luận")
    ap.add_argument("--gap", type=int, default=10, help="số frame không thấy sản phẩm để coi là sản phẩm mới")
    ap.add_argument("--headless", action="store_true", help="không mở cửa sổ (đo FPS, ghi video)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--save-video", help="ghi video kết quả ra file này")
    ap.add_argument("--device", default=None, help="0 (GPU) hoặc cpu; mặc định tự chọn")
    args = ap.parse_args()

    pipe = QCPipeline(device=args.device)
    print("Sản phẩm model nhận được:", pipe.product_names)
    print(f"Ngưỡng lỗi (chọn trên val): {pipe.defect_thr:.3f}")
    cap = open_source(args)
    if not cap.isOpened():
        sys.exit("[ERROR] Không mở được camera/video")
    ard = connect_arduino(args.arduino)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT.mkdir(exist_ok=True)
    (OUT / "snapshots").mkdir(exist_ok=True)
    report = open(OUT / f"report_{stamp}.csv", "w", newline="", encoding="utf-8")
    log = csv.writer(report)
    log.writerow(["bottle_id", "timestamp", "bottle_number", "result", "bottle_type", "defects", "reasons"])

    writer, writer_raw, recording = None, None, False
    if args.save_video:
        writer = "pending"
    window = deque(maxlen=args.accum)
    absent, item_no, logged = args.gap, 0, False
    fps_t, fps = time.time(), 0.0
    n, stats = 0, Counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        res = pipe.run(frame, args.expected)
        present = bool(res.products) or bool(res.defects)
        if present:
            if absent >= args.gap:  # sản phẩm mới vào khung hình
                window.clear()
                logged = False
            absent = 0
            window.append(res)
        else:
            absent += 1
        # Kết luận sau khi cộng dồn đủ frame (giống ACCUMULATION_FRAMES của Ron88)
        if present and not logged and len(window) == args.accum:
            item_no += 1
            status = Counter(r.status for r in window).most_common(1)[0][0]
            defects = sorted({x for r in window for x in r.defects})
            products = sorted({x for r in window for x in r.products})
            reasons = sorted({x for r in window if r.status == status for x in r.reasons})
            log.writerow([f"ITEM-{stamp}-{item_no:04d}", datetime.now().isoformat(timespec="seconds"), item_no,
                          status, "+".join(products) or "-", " + ".join(defects), " | ".join(reasons)])
            report.flush()
            stats[status] += 1
            logged = True
            print(f"#{item_no}: {status} {products} {defects}")
            if ard:
                ard.write(b"G" if status == "PASS" else b"R")

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1 / max(now - fps_t, 1e-6)) if fps else 1 / max(now - fps_t, 1e-6)
        fps_t = now
        vis = pipe.draw(frame, res, fps)
        h = vis.shape[0]
        cv2.putText(vis, f"PASS {stats['PASS']}  FAIL {stats['FAIL']}  REVIEW {stats['REVIEW']}" + ("  [REC]" if recording else ""),
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if writer == "pending":
            writer = cv2.VideoWriter(args.save_video, cv2.VideoWriter_fourcc(*"mp4v"), 15, (vis.shape[1], vis.shape[0]))
        if writer and writer != "pending":
            writer.write(vis)
        if recording:
            writer_raw.write(frame)
            rec_vis.write(vis)

        if not args.headless:
            cv2.imshow("VN Product QC (q: thoat, s: chup, r: ghi video)", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                t = datetime.now().strftime("%H%M%S_%f")[:-3]
                cv2.imwrite(str(OUT / "snapshots" / f"{t}_raw.jpg"), frame)
                cv2.imwrite(str(OUT / "snapshots" / f"{t}_qc.jpg"), vis)
                print("Đã lưu ảnh", t)
            if key == ord("r"):
                recording = not recording
                if recording:
                    t = datetime.now().strftime("%H%M%S")
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer_raw = cv2.VideoWriter(str(OUT / f"clip_{t}_raw.mp4"), fourcc, 15, (frame.shape[1], frame.shape[0]))
                    rec_vis = cv2.VideoWriter(str(OUT / f"clip_{t}_qc.mp4"), fourcc, 15, (vis.shape[1], vis.shape[0]))
                    print("Bắt đầu ghi", t)
                else:
                    writer_raw.release()
                    rec_vis.release()
                    print("Dừng ghi")
        if args.max_frames and n >= args.max_frames:
            break

    cap.release()
    if writer and writer != "pending":
        writer.release()
    report.close()
    cv2.destroyAllWindows()
    with open(OUT / f"summary_{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in [("frames", n), ("items", item_no), ("avg_fps", round(fps, 2)), ("session_date", stamp),
                     *[(f"n_{s}", stats[s]) for s in ("PASS", "FAIL", "REVIEW")]]:
            w.writerow([k, v])
    print(f"Xong: {n} frame, {item_no} sản phẩm, FPS ~{fps:.1f}. Log: {report.name}")


if __name__ == "__main__":
    main()
