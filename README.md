# Hệ thống Camera AI kiểm tra lỗi bao bì sản phẩm hãng Việt Nam

Đề tài cuối kì môn Computer Vision. Hệ thống nhận sản phẩm của các hãng phổ biến ở Việt Nam, tìm lỗi bao bì chai (nắp lỏng, mất nắp, thiếu nước, thiếu nhãn), rồi kết luận `PASS`, `FAIL` hoặc `REVIEW`. Có demo trên ảnh, video và camera real-time.

## Cấu trúc repo

```text
vn-product-qc/
├── app/
│   └── streamlit_app.py          # Demo trên trình duyệt: tab Ảnh, Video, Chụp từ camera
├── arduino/
│   └── ron88_servo_control/      # [gốc] Servo đẩy sản phẩm lỗi ra khỏi băng chuyền
├── configs/
│   ├── brand.yaml                # Tầng 1: nguồn dataset, model, tham số train, quy tắc chọn model
│   ├── defect.yaml               # Tầng 2: như trên, thêm clip_regex để chia tập theo video
│   └── defect_frame.yaml         # Đối chứng: tầng 2 chia theo frame (có rò rỉ)
├── gold/brand/                   # Gold test: mapping.csv (g001–g100 → ảnh test), classes.txt
├── inference_result/             # Log CSV của script real-time (mỗi sản phẩm một dòng) và file tổng hợp
├── model/                        # [gốc] Trọng số YOLOv8s của repo Ron 88, giữ để tham chiếu
├── results/                      # Số liệu sinh tự động (csv, json), không gõ tay
│   ├── brand/                    #   data_card, data_quality, split, metric val/test, mức ảnh, độ bền, theo điều kiện ảnh
│   ├── defect/                   #   như trên, thêm per_clip.csv (kết quả theo từng video)
│   ├── defect_frame/             #   kết quả của cách chia theo frame, để so sánh
│   └── demo_video/               #   log của video mô phỏng băng chuyền
├── script/
│   ├── realtime_vn_qc.py         # Camera real-time / file video: 2 model, cộng dồn 5 frame, log CSV, Arduino tùy chọn
│   ├── ron88_defect_production.py  # [gốc] Bản gốc của script trên
│   └── capture_dataset.py        # [gốc] Chụp ảnh từ webcam để làm dữ liệu
├── src/
│   ├── pipeline.py               # QCPipeline: chạy 2 model trên một khung hình, gọi rule engine, vẽ kết quả
│   └── qc_utils.py               # Rule engine decide() PASS/FAIL/REVIEW, khoảng tin cậy Wilson, chọn ngưỡng, kiểm tra ngày
├── streamlit/
│   └── ron88_dashboard.py        # [gốc, có sửa] Dashboard thống kê từ log CSV của camera
├── tests/
│   └── test_qc_utils.py          # Kiểm thử rule engine
└── tools/                        # Script chạy theo thứ tự trong mục "Chạy toàn bộ"
    ├── common.py                 # Đường dẫn, đọc config, chọn thiết bị
    ├── download_roboflow.py      # Tải dataset, ghi data_card.json
    ├── prepare_split.py          # Gom nhóm ảnh trùng, chia 70/15/15 theo nhóm hoặc theo video, kiểm tra rò rỉ
    ├── train.py                  # Finetune YOLO11
    ├── evaluate.py               # Chọn model trên val; metric test mức hộp, mức ảnh, theo video; tốc độ
    ├── image_analysis.py         # Đánh giá theo ảnh: đặc trưng ảnh, Recall theo điều kiện, độ bền, ảnh sai
    ├── gold.py                   # Xuất ảnh để nhóm gán nhãn; nhập nhãn và so khớp với nhãn gốc
    ├── make_demo_grid.py         # Lưới ảnh kết quả pipeline cho báo cáo
    ├── make_demo_video.py        # Ghép video mô phỏng băng chuyền từ các video test
    ├── make_report_assets.py     # Bảng LaTeX và hình cho báo cáo
    ├── make_slides.py            # Slide HTML → PDF
    ├── make_script_pdf.py        # Kịch bản thuyết trình Markdown → PDF
    └── package_report.py         # Đóng gói báo cáo cho Overleaf
```

Không nằm trong repo: `data/` (dataset), `runs/` và `weights/` (kết quả train, trọng số), `.env` (khoá API), báo cáo LaTeX và slide.

Các mục đánh dấu `[gốc]` lấy từ [jihadakbr/water-bottle-quality-inspection](https://github.com/jihadakbr/water-bottle-quality-inspection) (hệ thống kiểm tra chai Ron 88). Repo gốc không ghi license; mọi quyền với phần code và model gốc thuộc tác giả repo gốc. Bản này chỉ phục vụ mục đích học tập, và nhóm sẽ gỡ phần của repo gốc nếu tác giả yêu cầu. Lịch sử commit gốc được giữ nguyên để ghi rõ nguồn. `src/qc_utils.py` và `tests/` lấy từ repo giữa kì của nhóm ([wokhyu/packaging-qc-camera-ai](https://github.com/wokhyu/packaging-qc-camera-ai)); các phần còn lại do nhóm viết mới.

## Dữ liệu

| Model | Dataset | Vai trò |
| --- | --- | --- |
| `brand` | Roboflow, xem `results/brand/data_card.json` | Nhận sản phẩm hãng Việt Nam, so với sản phẩm kì vọng |
| `defect` | Roboflow, xem `results/defect/data_card.json` | Lỗi chai: `losse_cap`, `no_cap`, `underfilled`, `miss_label` |

Hai dataset có bộ nhãn khác nhau nên được train thành hai model, không gộp. Dữ liệu, weight và khóa API không nằm trong Git.

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install ultralytics roboflow streamlit opencv-python pandas scikit-learn seaborn plotly pyserial
copy .env.example .env    # rồi điền ROBOFLOW_API_KEY
```

## Chạy toàn bộ

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py tools/download_roboflow.py --cfg brand      # tải, ghi results/brand/data_card.json
& $py tools/prepare_split.py --cfg brand          # chia 70/15/15 theo nhóm ảnh gốc, chống rò rỉ
& $py tools/train.py --cfg brand                  # finetune YOLO
& $py tools/evaluate.py --cfg brand --gold        # metric test, gold test, latency; copy weights/brand.pt
& $py tools/image_analysis.py --cfg brand         # đánh giá theo ảnh: đặc trưng, Recall theo điều kiện, độ bền, ảnh sai
# lặp lại với --cfg defect (chia tập theo video, xem configs/defect.yaml: clip_regex)
& $py tools/prepare_split.py --cfg defect_frame   # đối chứng: chia theo frame, để đo ảnh hưởng của rò rỉ
& $py tools/make_demo_video.py                    # video mô phỏng băng chuyền từ các video test
& $py tools/make_report_assets.py                 # bảng và hình cho report/
& $py tools/make_slides.py                        # slides/slides.pdf
& $py tools/make_script_pdf.py                    # slides/kich_ban_thuyet_trinh.pdf
& $py tools/package_report.py                     # report_overleaf.zip
```

Dataset `defect` là frame cắt từ 17 video. Chia theo ảnh làm frame gần trùng nằm ở cả train và test, nên `prepare_split.py` chia theo video (`clip_regex`). Chọn model: mAP50-95 cao nhất trên val; model nhỏ hơn kém không quá `select_tolerance` (0,02) thì ưu tiên model nhỏ.

## Kết quả chính

Số liệu đầy đủ trong `results/<tên>/summary.json`.

| | `brand` (YOLO11n) | `defect` (YOLO11n, chia theo video) |
| --- | --- | --- |
| mAP50 / mAP50-95 test | 0,879 / 0,729 | 0,998 / 0,708 |
| Mức ảnh | 94,5% ảnh đúng sản phẩm (146 ảnh) | Recall 100%, Specificity 100% (899 frame, 5 video) |
| Biến đổi làm giảm mạnh nhất | Mờ chuyển động: mAP50 0,58 | Nhiễu σ=20: Recall ảnh lỗi 12% |

### Gán nhãn thủ công (gold test)

1. `python tools/gold.py export --cfg brand --n 100` tạo `gold/brand/to_label.zip` và `gold/brand/classes.txt`.
2. Tạo project Object Detection trên Roboflow, tạo đúng các lớp trong `classes.txt`, upload zip.
3. Chia ảnh cho các thành viên. Mỗi người gán nhãn phần của mình, rồi soát chéo 10 ảnh của bạn khác.
4. Export dạng YOLOv11, **không resize, không augmentation**, giải nén vào `gold/brand/labeled/`.
5. `python tools/gold.py import --cfg brand` tạo `results/brand/label_agreement.json`, rồi chạy `python tools/evaluate.py --cfg brand --gold`.

## Demo

```powershell
# Ảnh, video, chụp camera trên trình duyệt
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
# Camera real-time (q thoát, s chụp, r ghi video)
.\.venv\Scripts\python.exe script/realtime_vn_qc.py --cam 0 --expected "<tên lớp sản phẩm>"
# Chạy trên file video (ví dụ video mô phỏng băng chuyền)
.\.venv\Scripts\python.exe script/realtime_vn_qc.py --source results/demo_video/input.mp4 --headless --save-video results/demo_video/output.mp4
# Dashboard thống kê từ log camera
.\.venv\Scripts\streamlit.exe run streamlit/ron88_dashboard.py
```

## Kiểm thử

```powershell
python tests/test_qc_utils.py
```

## Báo cáo và slide

`tools/make_report_assets.py`, `tools/make_slides.py` và `tools/package_report.py` sinh bảng, hình, slide và gói Overleaf từ `results/`. Thư mục `report/` và `slides/` không đưa lên repo.
