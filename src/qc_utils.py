"""Hàm dùng chung cho thí nghiệm QC bao bì. Chỉ dùng thư viện chuẩn của Python."""
from __future__ import annotations

import calendar
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
NAME_RE = re.compile(r"^(?P<serial>\d+)[_-]?(?P<view>side|top)", re.IGNORECASE)


# ---------- Dữ liệu và split ----------


@dataclass(frozen=True)
class Item:
    path: str
    serial: str
    view: str
    label: int  # 1 = damaged, 0 = intact


def parse_name(filename: str) -> tuple[str, str]:
    """Tách serial và view từ `123side.png` hoặc `123_top_png.rf.abc.jpg`."""
    match = NAME_RE.match(Path(filename).name)
    if match is None:
        raise ValueError(f"Không đọc được serial/view từ tên file: {filename}")
    return match["serial"], match["view"].lower()


def scan_dataset(root: str | Path, damaged_class: int = 0) -> list[Item]:
    """Đọc dataset YOLO có dạng `.../images/x.jpg` và `.../labels/x.txt`."""
    items = []
    for image in sorted(Path(root).rglob("*")):
        if image.suffix.lower() not in IMAGE_SUFFIXES or image.parent.name != "images":
            continue
        label_file = image.parent.parent / "labels" / f"{image.stem}.txt"
        if not label_file.exists():
            raise FileNotFoundError(f"Thiếu file nhãn: {label_file}")
        classes = {
            int(line.split()[0])
            for line in label_file.read_text().splitlines()
            if line.strip()
        }
        if len(classes) != 1:
            raise ValueError(f"Mỗi ảnh phải có đúng một lớp: {label_file} có {classes}")
        serial, view = parse_name(image.name)
        items.append(Item(str(image), serial, view, int(damaged_class in classes)))
    return items


def validate_dataset(items: list[Item]) -> list[str]:
    """Trả về danh sách vấn đề; rỗng nghĩa là mỗi package có đúng 2 view cùng nhãn."""
    by_serial = defaultdict(list)
    for item in items:
        by_serial[item.serial].append(item)
    problems = []
    for serial, group in sorted(by_serial.items()):
        if sorted(item.view for item in group) != ["side", "top"]:
            problems.append(f"{serial}: view không đủ hoặc bị trùng")
        if len({item.label for item in group}) != 1:
            problems.append(f"{serial}: hai view khác nhãn")
    return problems


def image_split(
    items: list[Item], ratios: tuple[float, float] = (0.7, 0.2), seed: int = 42
) -> dict[str, list[Item]]:
    """Split ngẫu nhiên theo ảnh như E0, có thể gây rò rỉ theo package."""
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    n_train = round(len(shuffled) * ratios[0])
    n_val = round(len(shuffled) * ratios[1])
    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def package_folds(items: list[Item], k: int = 5, seed: int = 42) -> dict[str, int]:
    """Gán mỗi package vào một fold, cân bằng theo nhãn."""
    labels = {item.serial: item.label for item in items}
    rng = random.Random(seed)
    folds = {}
    for label in (0, 1):
        serials = sorted(serial for serial, value in labels.items() if value == label)
        rng.shuffle(serials)
        for index, serial in enumerate(serials):
            folds[serial] = index % k
    return folds


def fold_split(
    items: list[Item], folds: dict[str, int], test_fold: int, k: int = 5
) -> dict[str, list[Item]]:
    """Fold test_fold làm test, fold kế tiếp làm val, còn lại làm train."""
    val_fold = (test_fold + 1) % k
    split = {"train": [], "val": [], "test": []}
    for item in items:
        fold = folds[item.serial]
        name = "test" if fold == test_fold else "val" if fold == val_fold else "train"
        split[name].append(item)
    return split


def leak_report(train: list[Item], test: list[Item]) -> dict[str, int]:
    """Đếm số package của test cũng xuất hiện trong train."""
    train_serials = {item.serial for item in train}
    test_serials = {item.serial for item in test}
    return {
        "test_packages": len(test_serials),
        "leaked_packages": len(test_serials & train_serials),
    }


# ---------- Metric ----------


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson cho một tỉ lệ."""
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    denominator = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return (max(0.0, center - margin), min(1.0, center + margin))


def evaluate_at(scores: list[float], labels: list[int], threshold: float) -> dict[str, float]:
    """Metric nhị phân, damaged là lớp dương, dự đoán dương khi score >= threshold."""
    tp = sum(s >= threshold and y == 1 for s, y in zip(scores, labels))
    fp = sum(s >= threshold and y == 0 for s, y in zip(scores, labels))
    fn = sum(s < threshold and y == 1 for s, y in zip(scores, labels))
    tn = sum(s < threshold and y == 0 for s, y in zip(scores, labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / len(labels) if labels else 0.0,
        "escape_rate": fn / (tp + fn) if tp + fn else 0.0,
        "false_reject_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


def pick_threshold(
    scores: list[float], labels: list[int], target_recall: float = 0.95
) -> dict[str, float]:
    """Trong các ngưỡng đạt Recall mục tiêu, chọn Precision cao nhất, hòa thì ngưỡng cao hơn."""
    candidates = sorted(set(scores) | {0.0}, reverse=True)
    best = None
    for threshold in candidates:
        result = evaluate_at(scores, labels, threshold)
        if result["recall"] >= target_recall and (
            best is None or result["precision"] > best["precision"]
        ):
            best = result
    return best


def package_scores(items: list[Item], image_scores: dict[str, float]) -> dict[str, float]:
    """Gộp view theo luật OR: score package là score lớn nhất của các view."""
    scores = defaultdict(float)
    for item in items:
        scores[item.serial] = max(scores[item.serial], image_scores[item.path])
    return dict(scores)


# ---------- Ngày tháng ----------

DATE_TOKEN_RE = re.compile(
    r"\d{4}[/.\-]\d{1,2}[/.\-]\d{1,2}|\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}|\d{1,2}[/.\-]\d{4}"
)
KEYWORD_RE = re.compile(
    r"(?P<mfg>NSX|NG[AÀ]Y\s*SX|MFG|MFD)|(?P<exp>HSD|H[AẠ]N\s*SD|EXP(?:IRY)?|BEST\s*BEFORE)",
    re.IGNORECASE,
)
OCR_TOKEN_RE = re.compile(r"[0-9OoIl]+(?:[/.\-][0-9OoIl]+)+")
OCR_DIGIT_MAP = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1"})


@dataclass(frozen=True)
class ParsedDate:
    value: date
    alternative: date | None = None  # Cách đọc còn lại khi DD/MM và MM/DD đều hợp lệ


def normalize_ocr(text: str) -> str:
    """Sửa lỗi OCR hay gặp trong cụm ngày, ví dụ `1O/12/2O26`."""
    return OCR_TOKEN_RE.sub(lambda match: match[0].translate(OCR_DIGIT_MAP), text)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_date(token: str, dayfirst: bool = True) -> ParsedDate | None:
    parts = re.split(r"[/.\-]", token.strip())
    if not all(part.isdigit() for part in parts):
        return None
    if len(parts) == 2:
        month, year = int(parts[0]), int(parts[1])
        if not 1 <= month <= 12:
            return None
        return ParsedDate(date(year, month, calendar.monthrange(year, month)[1]))
    if len(parts) != 3:
        return None
    if len(parts[0]) == 4:
        value = _safe_date(int(parts[0]), int(parts[1]), int(parts[2]))
        return ParsedDate(value) if value else None
    first, second, year = int(parts[0]), int(parts[1]), int(parts[2])
    year += 2000 if year < 100 else 0
    day_month = _safe_date(year, second, first)
    month_day = _safe_date(year, first, second)
    primary, other = (day_month, month_day) if dayfirst else (month_day, day_month)
    if primary is None:
        return ParsedDate(other) if other else None
    return ParsedDate(primary, other if other != primary else None)


def extract_dates(text: str, dayfirst: bool = True) -> dict[str, ParsedDate | None]:
    """Tìm MFG/EXP theo từ khóa. Không có từ khóa thì chỉ nhận trường hợp đúng 2 ngày."""
    text = normalize_ocr(text)
    found = {"mfg": None, "exp": None}
    matches = list(KEYWORD_RE.finditer(text))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        token = DATE_TOKEN_RE.search(text, match.end(), end)
        if token and found[match.lastgroup] is None:
            found[match.lastgroup] = parse_date(token[0], dayfirst)
    if not matches:
        dates = [parse_date(token, dayfirst) for token in DATE_TOKEN_RE.findall(text)]
        dates = sorted((d for d in dates if d), key=lambda d: d.value)
        if len(dates) == 2:
            found["mfg"], found["exp"] = dates
    return found


def _date_status(mfg: date | None, exp: date, today: date) -> str:
    if (mfg is not None and mfg >= exp) or (mfg is not None and mfg > today):
        return "INVALID"
    return "EXPIRED" if exp < today else "VALID"


def check_dates(mfg: ParsedDate | None, exp: ParsedDate | None, today: date) -> str:
    """Trả về VALID, EXPIRED, INVALID, UNREADABLE hoặc AMBIGUOUS."""
    if exp is None:
        return "UNREADABLE"
    mfg_values = [mfg.value, mfg.alternative or mfg.value] if mfg else [None]
    exp_values = [exp.value, exp.alternative or exp.value]
    statuses = {_date_status(m, e, today) for m in mfg_values for e in exp_values}
    return statuses.pop() if len(statuses) == 1 else "AMBIGUOUS"


# ---------- Tem nhãn và rule engine ----------


def label_status(
    label_box: tuple[float, float, float, float] | None,
    package_box: tuple[float, float, float, float],
    expected_center: tuple[float, float] = (0.5, 0.5),
    max_offset: float = 0.15,
) -> str:
    """So tâm tem với vị trí chuẩn, tính theo tỉ lệ kích thước kiện. Box dạng xyxy."""
    if label_box is None:
        return "MISSING"
    x1, y1, x2, y2 = package_box
    center_x = ((label_box[0] + label_box[2]) / 2 - x1) / (x2 - x1)
    center_y = ((label_box[1] + label_box[3]) / 2 - y1) / (y2 - y1)
    offset = max(abs(center_x - expected_center[0]), abs(center_y - expected_center[1]))
    return "SKEWED" if offset > max_offset else "OK"


@dataclass
class Decision:
    status: str
    reasons: list[str] = field(default_factory=list)


def decide(
    defect_score: float,
    label: str,
    date_status_value: str | None,
    ocr_confidence: float | None,
    defect_threshold: float,
    review_margin: float = 0.1,
    min_ocr_confidence: float = 0.6,
    product: str = "OK",
) -> Decision:
    """FAIL được ưu tiên trên REVIEW. OCR confidence thấp không được tự kết luận FAIL.

    `ocr_confidence=None` nghĩa là không chạy OCR: bỏ qua nhánh kiểm tra ngày.
    `product`: "OK" (đúng sản phẩm kì vọng), "WRONG" (sai sản phẩm), "NONE" (không thấy sản phẩm),
    "UNVERIFIED" (thấy vật thể nhưng không nhận được hãng để so với sản phẩm kì vọng).
    """
    fail, review = [], []
    if product == "WRONG":
        fail.append("Sai sản phẩm")
    elif product == "NONE":
        review.append("Không thấy sản phẩm")
    elif product == "UNVERIFIED":
        review.append("Chưa xác định được hãng sản phẩm")
    if defect_score >= defect_threshold:
        fail.append(f"Lỗi bao bì, score {defect_score:.2f}")
    elif defect_score >= defect_threshold - review_margin:
        review.append(f"Score lỗi gần ngưỡng: {defect_score:.2f}")
    if label == "MISSING":
        fail.append("Thiếu nhãn")
    elif label == "SKEWED":
        fail.append("Tem lệch")
    elif label != "OK":
        review.append(f"Trạng thái tem không rõ: {label}")
    if ocr_confidence is None:
        pass
    elif ocr_confidence < min_ocr_confidence:
        review.append(f"OCR confidence thấp: {ocr_confidence:.2f}")
    elif date_status_value in {"EXPIRED", "INVALID"}:
        fail.append("Hết hạn" if date_status_value == "EXPIRED" else "Ngày không hợp lệ")
    elif date_status_value != "VALID":
        review.append(f"Không kết luận được ngày: {date_status_value}")
    if fail:
        return Decision("FAIL", fail + review)
    return Decision("REVIEW", review) if review else Decision("PASS")
