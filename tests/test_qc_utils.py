import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import qc_utils as qc


def make_items(n_packages=20):
    items = []
    for index in range(n_packages):
        serial = f"{index:04d}"
        label = index % 2
        for view in ("side", "top"):
            items.append(qc.Item(f"/d/images/{serial}_{view}.jpg", serial, view, label))
    return items


class SplitTests(unittest.TestCase):
    def test_parse_name(self):
        self.assertEqual(qc.parse_name("0456_top_png.rf.abc.jpg"), ("0456", "top"))
        self.assertEqual(qc.parse_name("0456side.png"), ("0456", "side"))
        with self.assertRaises(ValueError):
            qc.parse_name("damaged 2.jfif")

    def test_scan_and_validate(self):
        with tempfile.TemporaryDirectory() as tmp:
            images = Path(tmp) / "train" / "images"
            labels = Path(tmp) / "train" / "labels"
            images.mkdir(parents=True)
            labels.mkdir()
            for name, cls in (("1_side", 0), ("1_top", 0), ("2_side", 1)):
                (images / f"{name}.jpg").write_bytes(b"")
                (labels / f"{name}.txt").write_text(f"{cls} .5 .5 .5 .5\n")
            items = qc.scan_dataset(tmp, damaged_class=0)
        self.assertEqual(len(items), 3)
        self.assertEqual({i.serial: i.label for i in items}, {"1": 1, "2": 0})
        self.assertEqual(qc.validate_dataset(items), ["2: view không đủ hoặc bị trùng"])

    def test_no_serial_across_folds(self):
        items = make_items()
        folds = qc.package_folds(items, k=5)
        seen_test = set()
        for fold in range(5):
            split = qc.fold_split(items, folds, fold, k=5)
            train, val, test = (
                {i.serial for i in split[name]} for name in ("train", "val", "test")
            )
            self.assertFalse(train & test or train & val or val & test)
            self.assertEqual(qc.leak_report(split["train"], split["test"])["leaked_packages"], 0)
            seen_test |= test
        self.assertEqual(len(seen_test), 20)

    def test_folds_are_balanced(self):
        items = make_items()
        folds = qc.package_folds(items, k=5)
        for fold in range(5):
            test = qc.fold_split(items, folds, fold, k=5)["test"]
            self.assertEqual(sum(i.label for i in test), len(test) // 2)

    def test_image_split_can_leak(self):
        split = qc.image_split(make_items(100))
        self.assertEqual(len(split["train"]) + len(split["val"]) + len(split["test"]), 200)
        self.assertGreater(qc.leak_report(split["train"], split["test"])["leaked_packages"], 0)


class MetricTests(unittest.TestCase):
    def test_wilson_matches_report(self):
        low, high = qc.wilson_interval(33, 40)
        self.assertAlmostEqual(low, 0.680, places=3)
        self.assertAlmostEqual(high, 0.913, places=3)

    def test_evaluate(self):
        result = qc.evaluate_at([0.9, 0.8, 0.2, 0.1], [1, 0, 1, 0], 0.5)
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["tn"]), (1, 1, 1, 1))
        self.assertEqual(result["escape_rate"], 0.5)

    def test_pick_threshold(self):
        result = qc.pick_threshold([0.9, 0.7, 0.6, 0.2], [1, 1, 0, 0], target_recall=1.0)
        self.assertEqual(result["threshold"], 0.7)
        self.assertEqual(result["precision"], 1.0)

    def test_pick_threshold_zero_score_positive(self):
        result = qc.pick_threshold([0.0, 0.5], [1, 0], target_recall=1.0)
        self.assertEqual(result["threshold"], 0.0)

    def test_or_rule(self):
        items = [
            qc.Item("a", "1", "side", 1),
            qc.Item("b", "1", "top", 1),
            qc.Item("c", "2", "side", 0),
            qc.Item("d", "2", "top", 0),
        ]
        scores = qc.package_scores(items, {"a": 0.1, "b": 0.9, "c": 0.2, "d": 0.3})
        self.assertEqual(scores, {"1": 0.9, "2": 0.3})


class DateTests(unittest.TestCase):
    today = date(2026, 11, 1)

    def test_formats(self):
        self.assertEqual(qc.parse_date("25/12/2026").value, date(2026, 12, 25))
        self.assertEqual(qc.parse_date("25.12.26").value, date(2026, 12, 25))
        self.assertEqual(qc.parse_date("2026-12-25").value, date(2026, 12, 25))
        self.assertEqual(qc.parse_date("02/2028").value, date(2028, 2, 29))
        self.assertIsNone(qc.parse_date("32/13/2026"))

    def test_month_first_fallback(self):
        self.assertEqual(qc.parse_date("12/25/2026").value, date(2026, 12, 25))

    def test_alternative_reading(self):
        parsed = qc.parse_date("03/04/2026")
        self.assertEqual(parsed.value, date(2026, 4, 3))
        self.assertEqual(parsed.alternative, date(2026, 3, 4))

    def test_extract_keywords(self):
        dates = qc.extract_dates("NSX: 1O/O1/2026 HSD: 10/01/2027 LOT A1")
        self.assertEqual(dates["mfg"].value, date(2026, 1, 10))
        self.assertEqual(dates["exp"].value, date(2027, 1, 10))
        dates = qc.extract_dates("EXP 2027-05-01")
        self.assertEqual(dates["exp"].value, date(2027, 5, 1))
        self.assertIsNone(dates["mfg"])

    def test_keyword_does_not_steal_next_date(self):
        dates = qc.extract_dates("NSX HSD 20/01/2027")
        self.assertIsNone(dates["mfg"])
        self.assertEqual(dates["exp"].value, date(2027, 1, 20))

    def test_check_dates(self):
        parse = qc.parse_date
        self.assertEqual(qc.check_dates(parse("20/01/2026"), parse("20/01/2027"), self.today), "VALID")
        self.assertEqual(qc.check_dates(None, parse("20/01/2026"), self.today), "EXPIRED")
        self.assertEqual(qc.check_dates(None, parse("2026-11-01"), self.today), "VALID")
        self.assertEqual(qc.check_dates(parse("20/01/2027"), parse("20/01/2026"), self.today), "INVALID")
        self.assertEqual(qc.check_dates(None, None, self.today), "UNREADABLE")

    def test_ambiguous_only_when_decision_changes(self):
        self.assertEqual(qc.check_dates(None, qc.parse_date("12/10/2026"), self.today), "AMBIGUOUS")
        self.assertEqual(qc.check_dates(None, qc.parse_date("03/04/2027"), self.today), "VALID")


class RuleTests(unittest.TestCase):
    def test_label_status(self):
        package = (0, 0, 100, 100)
        self.assertEqual(qc.label_status(None, package), "MISSING")
        self.assertEqual(qc.label_status((40, 40, 60, 60), package), "OK")
        self.assertEqual(qc.label_status((70, 40, 90, 60), package), "SKEWED")

    def test_pass(self):
        self.assertEqual(qc.decide(0.1, "OK", "VALID", 0.9, 0.5).status, "PASS")

    def test_fail_reasons(self):
        result = qc.decide(0.9, "MISSING", "EXPIRED", 0.9, 0.5)
        self.assertEqual(result.status, "FAIL")
        self.assertEqual(len(result.reasons), 3)

    def test_review(self):
        self.assertEqual(qc.decide(0.45, "OK", "VALID", 0.9, 0.5).status, "REVIEW")
        self.assertEqual(qc.decide(0.1, "OK", "AMBIGUOUS", 0.9, 0.5).status, "REVIEW")

    def test_low_ocr_confidence_never_fails_on_date(self):
        self.assertEqual(qc.decide(0.1, "OK", "EXPIRED", 0.3, 0.5).status, "REVIEW")

    def test_fail_beats_review(self):
        result = qc.decide(0.9, "OK", "VALID", 0.3, 0.5)
        self.assertEqual(result.status, "FAIL")
        self.assertEqual(len(result.reasons), 2)

    def test_without_ocr_skips_date_branch(self):
        self.assertEqual(qc.decide(0.1, "OK", None, None, 0.5).status, "PASS")
        result = qc.decide(0.9, "OK", None, None, 0.5)
        self.assertEqual(result.status, "FAIL")
        self.assertEqual(len(result.reasons), 1)

    def test_wrong_product_fails(self):
        result = qc.decide(0.1, "OK", None, None, 0.5, product="WRONG")
        self.assertEqual(result.status, "FAIL")
        self.assertEqual(result.reasons, ["Sai sản phẩm"])

    def test_unverified_product_is_review(self):
        result = qc.decide(0.1, "OK", None, None, 0.5, product="UNVERIFIED")
        self.assertEqual(result.status, "REVIEW")
        self.assertEqual(result.reasons, ["Chưa xác định được hãng sản phẩm"])

    def test_no_product_is_review(self):
        self.assertEqual(qc.decide(0.1, "OK", None, None, 0.5, product="NONE").status, "REVIEW")
        self.assertEqual(qc.decide(0.9, "OK", None, None, 0.5, product="NONE").status, "FAIL")


if __name__ == "__main__":
    unittest.main()
