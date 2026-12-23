"""Проверка привязки нагрузочного клиента к исходной сборке Z03."""

import unittest
from unittest.mock import patch

from scripts import load_test
from scripts.verify_golden import ROOT, verify_fixtures


class LoadPreflightTests(unittest.TestCase):
    def test_bad_bundle_stops_before_http(self):
        with (
            patch(
                "scripts.load_test.verify_bundle",
                side_effect=ValueError("model.joblib"),
            ),
            patch("scripts.load_test.HTTPConnection") as connection,
            self.assertRaisesRegex(ValueError, "model.joblib"),
        ):
            load_test.check_service(8084, [])
        connection.assert_not_called()

    def test_mismatched_metadata_is_rejected(self):
        manifest = verify_fixtures(ROOT)
        rows = load_test.read_rows("inputs.jsonl")
        reply = {
            "request_id": rows[0]["request_id"],
            "prediction": 22994.703066859,
            "model_version": "v1",
            "data_version": "d1",
            "code_version": "wrong",
            "fallback_used": False,
        }
        with (
            patch("scripts.load_test.verify_bundle", return_value=manifest),
            patch("scripts.load_test.wait_ready"),
            patch("scripts.load_test.send", return_value=(1, None, reply)),
            self.assertRaisesRegex(ValueError, "code_version"),
        ):
            load_test.check_service(8084, rows)
