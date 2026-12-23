"""Проверки POST /predict через Uvicorn с управляемой моделью."""

import json
import socket
import time
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from http.client import HTTPConnection
from io import StringIO
from threading import Thread
from unittest import TestCase
from unittest.mock import Mock

import uvicorn

from service.http_service import create_app

VERSIONS = {"model_version": "v1", "code_version": "test", "data_version": "d1"}
BASE = {
    "observed_at": "2017-01-03T12:00:00",
    "zone_1_power": 32000.0,
    "request_id": "z04-case",
}


class HttpContractTests(TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = Mock()
        cls.app = create_app(model=cls.model, build_info=VERSIONS)
        sock = socket.socket()
        cls.addClassCleanup(sock.close)
        sock.bind(("127.0.0.1", 0))
        cls.port = sock.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(cls.app, log_config=None, access_log=False)
        )
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()

        def stop_server() -> None:
            server.should_exit = True
            thread.join(timeout=5)

        cls.addClassCleanup(stop_server)
        deadline = time.monotonic() + 5
        while not server.started:
            if not thread.is_alive() or time.monotonic() >= deadline:
                raise RuntimeError("Uvicorn failed to start")
            time.sleep(0.01)

    def setUp(self) -> None:
        self.app.state.ready = True
        self.model.predict.side_effect = None
        self.model.predict.return_value = [32100.0]

    def check_request(self, payload, status, reason="", *, raw=None):
        self.model.predict.reset_mock()
        body = raw if raw is not None else json.dumps(payload)
        connection = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            with redirect_stdout(StringIO()) as output:
                connection.request(
                    "POST", "/predict", body, {"Content-Type": "application/json"}
                )
                response = connection.getresponse()
                result = json.load(response)
        finally:
            connection.close()

        self.assertEqual(response.status, status, result)
        record = json.loads(output.getvalue())  # Ровно одна запись приложения.
        self.assertEqual(record["http_status"], status)
        self.assertEqual(
            datetime.fromisoformat(record["timestamp"]).utcoffset(), timedelta(0)
        )
        for key, value in VERSIONS.items():
            self.assertEqual(record[key], value)
        request_id = result["request_id"]
        self.assertIsInstance(request_id, str)
        self.assertTrue(1 <= len(request_id) <= 128)
        self.assertEqual(record["request_id"], request_id)
        supplied = payload.get("request_id")
        if isinstance(supplied, str) and 1 <= len(supplied) <= 128:
            self.assertEqual(request_id, supplied)

        if status in (422, 503):
            self.model.predict.assert_not_called()
        else:
            self.model.predict.assert_called_once()
        if status == 200:
            self.assertEqual(
                result,
                {
                    **VERSIONS,
                    "request_id": request_id,
                    "prediction": 32100.0,
                    "fallback_used": False,
                },
            )
            self.assertEqual(record["prediction"], 32100.0)
            self.assertIs(record["fallback_used"], False)
        else:
            self.assertNotIn("prediction", result)
            self.assertNotIn("prediction", record)
            self.assertIn(reason, result["detail"])
            self.assertEqual(record["detail"], result["detail"])
            self.assertNotIn("private error", output.getvalue())

    def test_valid_inputs(self):
        without_id = BASE.copy()
        del without_id["request_id"]
        cases = [
            BASE,
            without_id,
            dict(BASE, request_id=None),
            dict(BASE, request_id="x"),
            dict(BASE, request_id="x" * 128),
            *(dict(BASE, zone_1_power=value) for value in (0, 5000, 60000)),
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                self.check_request(payload, 200)

    def test_missing_fields(self):
        for field in ("observed_at", "zone_1_power"):
            with self.subTest(field=field):
                payload = BASE.copy()
                del payload[field]
                self.check_request(payload, 422, f"{field}: Field required")

    def test_invalid_time(self):
        for value in (
            None,
            20170103,
            "",
            "2017-02-30T12:00:00",
            "2017-01-03T12:00:00+01:00",
            "2017-01-03T12:00:00Z",
            "2017-01-03T12:01:00",
            "2017-01-03T12:00:01",
            "2017-1-3T2:00:00",
        ):
            with self.subTest(value=value):
                self.check_request(dict(BASE, observed_at=value), 422, "observed_at")

    def test_invalid_load(self):
        for value in (None, "32000", True, [], -1):
            with self.subTest(value=value):
                self.check_request(dict(BASE, zone_1_power=value), 422, "zone_1_power")

    def test_non_finite_load(self):
        for token in ("1e309", "NaN", "Infinity"):
            with self.subTest(token=token):
                raw = json.dumps(BASE).replace("32000.0", token)
                self.check_request(BASE, 422, "zone_1_power", raw=raw)

    def test_invalid_request_id(self):
        for value in (11, "", "x" * 129):
            with self.subTest(value=value):
                self.check_request(dict(BASE, request_id=value), 422, "request_id")

    def test_extra_field_rejected_before_prediction(self):
        for failure in (None, RuntimeError("private error")):
            with self.subTest(failure=failure):
                self.model.predict.side_effect = failure
                self.check_request(dict(BASE, temperature=18), 422, "temperature")

    def test_not_ready(self):
        self.app.state.ready = False
        self.check_request(BASE, 503, "model unavailable")

    def test_model_failure(self):
        self.model.predict.side_effect = RuntimeError("private error")
        self.check_request(BASE, 500, "model prediction failed")

    def test_non_finite_prediction(self):
        for prediction in (float("nan"), float("inf")):
            with self.subTest(prediction=prediction):
                self.model.predict.return_value = [prediction]
                self.check_request(BASE, 500, "non-finite prediction")
