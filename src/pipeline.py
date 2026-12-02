"""Pipeline QC hai tầng dùng chung cho demo ảnh, video và camera.

Tầng 1 (model `brand`): nhận sản phẩm hãng Việt Nam, so với SKU kì vọng.
Tầng 2 (model `defect`): tìm lỗi chai (nắp lỏng, mất nắp, thiếu nước, thiếu nhãn).
Kết luận PASS / FAIL / REVIEW bằng qc_utils.decide (FAIL ưu tiên hơn REVIEW).
Ý tưởng hai tầng lấy từ repo Ron88 (jihadakbr/water-bottle-quality-inspection).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from qc_utils import decide

ROOT = Path(__file__).resolve().parents[1]

DEFECT_VI = {"losse_cap": "nắp lỏng", "loose_cap": "nắp lỏng", "no_cap": "mất nắp",
             "underfilled": "thiếu nước", "miss_label": "thiếu nhãn"}
LABEL_CLASSES = {"miss_label"}
COLORS = {"PASS": (34, 160, 70), "FAIL": (220, 40, 40), "REVIEW": (235, 160, 20)}


@dataclass
class Det:
    model: str
    name: str
    conf: float
    xyxy: tuple[int, int, int, int]


@dataclass
class QCResult:
    status: str
    reasons: list[str]
    product: str
    products: list[str]
    defects: list[str]
    defect_score: float
    detections: list[Det] = field(default_factory=list)
    ms: float = 0.0


def _font(size):
    for f in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


class QCPipeline:
    def __init__(self, brand_w=None, defect_w=None, brand_conf=0.5, defect_thr=None, imgsz=640, device=None):
        from ultralytics import YOLO

        brand_w = Path(brand_w or ROOT / "weights" / "brand.pt")
        defect_w = Path(defect_w or ROOT / "weights" / "defect.pt")
        self.brand = YOLO(str(brand_w)) if brand_w.exists() else None
        self.defect = YOLO(str(defect_w)) if defect_w.exists() else None
        assert self.brand or self.defect, "Không có weight nào trong weights/. Chạy tools/evaluate.py trước."
        self.brand_conf, self.imgsz, self.device = brand_conf, imgsz, device
        self.defect_classes = set(yaml.safe_load(open(ROOT / "configs" / "defect.yaml", encoding="utf-8"))["defect_classes"])
        self.defect_thr = defect_thr if defect_thr is not None else self._val_threshold()
        self.font, self.font_big = _font(18), _font(26)

    @staticmethod
    def _val_threshold(default=0.5):
        p = ROOT / "results" / "defect" / "summary.json"
        if p.exists():
            return float(json.load(open(p, encoding="utf-8"))["image_level"]["val_threshold"])
        return default

    @property
    def product_names(self):
        return list(self.brand.names.values()) if self.brand else []

    def _detect(self, model, tag, frame, conf):
        r = model.predict(frame, imgsz=self.imgsz, conf=conf, verbose=False, device=self.device)[0]
        return [Det(tag, model.names[int(c)], float(s), tuple(int(v) for v in b))
                for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]

    def run(self, frame_bgr: np.ndarray, expected: str | None = None) -> QCResult:
        t0 = time.perf_counter()
        dets = []
        if self.brand:
            dets += self._detect(self.brand, "brand", frame_bgr, self.brand_conf)
        if self.defect:
            dets += self._detect(self.defect, "defect", frame_bgr, min(0.25, self.defect_thr))
        products = sorted({d.name for d in dets if d.model == "brand"})
        defect_dets = [d for d in dets if d.model == "defect" and d.name in self.defect_classes]
        # Model defect thấy chai (lớp bottle hoặc một lỗi) cũng tính là có sản phẩm trong khung hình
        object_seen = any(d.model == "defect" and (d.name not in self.defect_classes and d.conf >= self.brand_conf
                                                   or d.name in self.defect_classes and d.conf >= self.defect_thr - 0.1)
                          for d in dets)
        if products:
            product = "WRONG" if expected and expected not in products else "OK"
        elif object_seen:
            product = "UNVERIFIED" if expected and self.brand else "OK"
        else:
            product = "NONE" if self.brand or self.defect else "OK"
        pkg = [d for d in defect_dets if d.name not in LABEL_CLASSES]
        score = max((d.conf for d in pkg), default=0.0)
        label = "MISSING" if any(d.name in LABEL_CLASSES and d.conf >= self.defect_thr for d in defect_dets) else "OK"
        dec = decide(score, label, None, None, self.defect_thr, product=product)
        found = sorted({d.name for d in defect_dets if d.conf >= self.defect_thr})
        reasons = []
        for r in dec.reasons:
            if r.startswith("Lỗi bao bì"):
                names = [DEFECT_VI.get(n, n) for n in found if n not in LABEL_CLASSES]
                r = f"Lỗi bao bì: {', '.join(names) or 'gần ngưỡng'} (score {score:.2f})"
            elif r == "Sai sản phẩm":
                r = f"Sai sản phẩm: thấy {', '.join(products)}, cần {expected}"
            reasons.append(r)
        return QCResult(dec.status, reasons, product, products, found, score, dets, (time.perf_counter() - t0) * 1000)

    def draw(self, frame_bgr: np.ndarray, res: QCResult, fps: float | None = None) -> np.ndarray:
        im = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(im)
        lw = max(2, im.width // 300)
        for det in res.detections:
            if det.model == "defect" and det.name in self.defect_classes and det.conf < self.defect_thr:
                continue
            if det.model == "brand":
                color = (40, 180, 70) if res.product != "WRONG" else (220, 40, 40)
            elif det.name in self.defect_classes:
                color = (255, 140, 0)
            else:
                color = (90, 140, 230)
            x0, y0, x1, y1 = det.xyxy
            d.rectangle([x0, y0, x1, y1], outline=color, width=lw)
            txt = f"{DEFECT_VI.get(det.name, det.name)} {det.conf:.2f}"
            tw = d.textlength(txt, font=self.font)
            d.rectangle([x0, max(0, y0 - 24), x0 + tw + 8, max(24, y0)], fill=color)
            d.text((x0 + 4, max(0, y0 - 23)), txt, fill="white", font=self.font)
        head = res.status + (f" | {fps:.1f} FPS" if fps else "")
        d.rectangle([0, 0, im.width, 40], fill=COLORS[res.status])
        d.text((10, 6), head, fill="white", font=self.font_big)
        y = 46
        for r in res.reasons[:4]:
            tw = d.textlength(r, font=self.font)
            d.rectangle([6, y, 16 + tw, y + 24], fill=(0, 0, 0))
            d.text((11, y + 2), r, fill="white", font=self.font)
            y += 28
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
