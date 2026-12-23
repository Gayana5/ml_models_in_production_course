"""Проверки golden-входов по контракту Z04 и соответствия эталонных прогнозов."""

import json
import re
from datetime import datetime
from math import isfinite
from pathlib import Path
from unittest import TestCase

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "golden"
OBSERVED_AT_FORMAT = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
)


class GoldenFixturesTests(TestCase):
    def setUp(self) -> None:
        self.inputs = [
            json.loads(line)
            for line in (GOLDEN_DIR / "inputs.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]

    def test_requests_match_z04_contract(self) -> None:
        self.assertGreaterEqual(len(self.inputs), 20)
        request_ids = set()
        for line_number, row in enumerate(self.inputs, start=1):
            with self.subTest(line=line_number):
                self.assertEqual(
                    set(row), {"observed_at", "zone_1_power", "request_id"}
                )
                request_id = row["request_id"]
                self.assertIsInstance(request_id, str)
                self.assertTrue(1 <= len(request_id) <= 128)
                self.assertNotIn(request_id, request_ids)
                request_ids.add(request_id)

                observed_at = row["observed_at"]
                self.assertIsInstance(observed_at, str)
                self.assertIsNotNone(OBSERVED_AT_FORMAT.fullmatch(observed_at))
                timestamp = datetime.fromisoformat(observed_at)
                self.assertEqual(timestamp.minute % 10, 0)
                self.assertEqual(timestamp.second, 0)

                power = row["zone_1_power"]
                self.assertIn(type(power), (int, float))
                self.assertTrue(isfinite(power))
                self.assertGreaterEqual(power, 0)

    def test_predictions_match_request_ids(self) -> None:
        request_ids = {row["request_id"] for row in self.inputs}
        prediction_ids = set()
        lines = (GOLDEN_DIR / "expected.jsonl").read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines, start=1):
            with self.subTest(line=line_number):
                row = json.loads(line)
                self.assertEqual(set(row), {"request_id", "prediction"})
                request_id = row["request_id"]
                self.assertIn(request_id, request_ids)
                self.assertNotIn(request_id, prediction_ids)
                prediction_ids.add(request_id)
                prediction = row["prediction"]
                self.assertIn(type(prediction), (int, float))
                self.assertTrue(isfinite(prediction))
        self.assertEqual(prediction_ids, request_ids)
