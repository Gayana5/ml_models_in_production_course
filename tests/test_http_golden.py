"""Проверки клиента без Docker и без импорта кода сервиса."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from scripts import check_http_golden as client
from scripts.verify_golden import ROOT, verify_fixtures


class HttpGoldenTests(unittest.TestCase):
    def setUp(self):
        self.manifest = verify_fixtures(ROOT)
        self.request = {"request_id": "golden-001"}
        self.expected = {**self.request, "prediction": 0.0}
        self.response = {
            **self.expected,
            "model_version": "v1",
            "data_version": "d1",
            "code_version": self.manifest["code_version"],
            "fallback_used": False,
        }

    def validate(self, actual):
        client.validate_response(self.request, self.expected, actual, self.manifest)

    def test_inclusive_absolute_tolerance(self):
        for number in (0, 0.0, -0.5e-6, 1e-6):
            self.validate({**self.response, "prediction": number})
        self.expected["prediction"] = 50000
        with self.assertRaisesRegex(ValueError, "prediction"):
            self.validate({**self.response, "prediction": 50000.00001})

    def test_invalid_predictions(self):
        for value in (True, False, None, "0", [], float("nan"), float("inf"), -1.01e-6):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "prediction"),
            ):
                self.validate({**self.response, "prediction": value})

    def test_wrong_metadata_and_missing_fields(self):
        for field in self.response:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.validate({k: v for k, v in self.response.items() if k != field})
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.validate({**self.response, field: "wrong"})
        for value in (True, 0, None):
            with self.assertRaisesRegex(ValueError, "fallback_used"):
                self.validate({**self.response, "fallback_used": value})

    def test_http_errors(self):
        with patch.object(client, "HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            for status, body in ((500, b"{}"), (302, b"{}"), (200, b"{"), (200, b"[]")):
                response.status = status
                response.read.return_value = body
                with (
                    self.subTest(status=status, body=body),
                    self.assertRaises(ValueError),
                ):
                    client.fetch(1234, "/ready")
            conn.return_value.request.side_effect = TimeoutError
            with self.assertRaises(TimeoutError):
                client.fetch(1234, "/ready")

    def test_not_ready(self):
        for reply in (
            {"status": "ready", "model_loaded": 1},
            {"status": "ok", "model_loaded": True},
            TimeoutError(),
        ):
            with (
                patch.object(client, "fetch", side_effect=[reply]),
                patch.object(client, "monotonic", side_effect=[0, 0, 2]),
                self.assertRaisesRegex(TimeoutError, "ready"),
            ):
                client.wait_ready(1234, 1)

    def test_all_requests_even_after_error(self):
        rows = (ROOT / "golden/expected.jsonl").read_text().splitlines()
        replies = [{**self.response, **json.loads(line)} for line in rows]
        for failure in ({"model_version": "v2"}, TimeoutError("timeout")):
            results: list[dict | TimeoutError] = list(replies)
            results[1] = (
                {**replies[1], **failure} if isinstance(failure, dict) else failure
            )
            output = StringIO()
            with (
                patch.object(client, "fetch", side_effect=results) as fetch,
                redirect_stdout(output),
            ):
                self.assertEqual(client.check_predictions(1234, self.manifest), 1)
            self.assertEqual(fetch.call_count, 20)
            self.assertIn("19/20", output.getvalue())
            self.assertIn("golden-002", output.getvalue())

    def test_cleanup_if_bundle_check_fails(self):
        with (
            patch.object(
                client, "docker", side_effect=["sha256:image", "our-container", ""]
            ) as docker,
            patch.object(
                client, "check_container_files", side_effect=ValueError("mismatch")
            ),
            self.assertRaisesRegex(ValueError, "mismatch"),
            client.running_container("example", self.manifest),
        ):
            self.fail("unexpected start")
        docker.assert_called_with("rm", "-f", "our-container")

    def test_wait_for_docker_port_publication(self):
        with (
            patch.object(
                client,
                "docker",
                side_effect=["sha256:image", "cid", "cid", "", "127.0.0.1:50001", ""],
            ) as docker,
            patch.object(client, "check_container_files"),
            patch.object(client, "sleep"),
            client.running_container("example", self.manifest) as port,
        ):
            self.assertEqual(port, 50001)
        docker.assert_called_with("rm", "-f", "cid")
