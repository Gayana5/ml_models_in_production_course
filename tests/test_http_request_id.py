"""Дополнительная проверка Z03 для запущенного HTTP-сервиса."""

import json
import math
import os
from unittest import TestCase
from urllib.request import Request, urlopen

SERVICE_URL = os.getenv("SERVICE_URL", "http://127.0.0.1:8000").rstrip("/")


class RequestIdTests(TestCase):
    def test_request_id_does_not_change_prediction(self) -> None:
        """INV. Идентификатор связывает запрос с ответом и не влияет на прогноз."""
        measurement = {"observed_at": "2017-01-09T12:00:00", "zone_1_power": 32_000.0}
        predictions = []
        for request_id in ("z03-inv-a", "z03-inv-b"):
            payload = {**measurement, "request_id": request_id}
            request = Request(
                f"{SERVICE_URL}/predict",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=10) as response:
                self.assertEqual(response.status, 200)
                result = json.load(response)

            self.assertEqual(result["request_id"], request_id)
            self.assertEqual(result["model_version"], "v1")
            self.assertEqual(result["data_version"], "d1")
            self.assertIs(result["fallback_used"], False)
            prediction = result["prediction"]
            self.assertIn(type(prediction), (int, float))
            self.assertTrue(math.isfinite(prediction))
            predictions.append(prediction)

        self.assertAlmostEqual(predictions[0], predictions[1], delta=1e-6)
