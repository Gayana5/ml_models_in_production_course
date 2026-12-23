"""Поведенческие проверки сохранённого конвейера по критериям Z03."""

from math import isfinite
from unittest import TestCase

import pandas as pd

from training.acceptance_model import load_candidate

# Входы и допуски зафиксированы в docs/z03-acceptance.md.
NUMERIC_TOLERANCE = 1e-6


class RidgeBehaviorTests(TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_candidate()

    def _predict(self, *rows: tuple[str, float]) -> list[float]:
        inputs = pd.DataFrame(list(rows), columns=["observed_at", "zone_1_power"])
        predictions = self.model.predict(inputs).tolist()
        self.assertEqual(
            len(predictions), len(rows), "Ожидается прогноз для каждой строки"
        )
        for prediction in predictions:
            self.assertTrue(
                isfinite(prediction), f"Получен неконечный прогноз {prediction!r}"
            )
        return predictions

    def test_inv_batch_order(self) -> None:
        """INV. Перестановка строк сохраняет прогноз для каждого входа."""
        row_a = ("2017-01-06T23:50:00", 29_760.0)
        row_b = ("2017-01-09T18:00:00", 43_254.68354)
        a, b = self._predict(row_a, row_b)
        reversed_b, reversed_a = self._predict(row_b, row_a)
        for name, first, second in (("A", a, reversed_a), ("B", b, reversed_b)):
            with self.subTest(row=name):
                self.assertAlmostEqual(first, second, delta=NUMERIC_TOLERANCE)

    def test_dir_higher_load(self) -> None:
        """DIR. Более высокая текущая нагрузка даёт более высокий прогноз."""
        observed_at = "2017-01-09T12:00:00"
        low, high = self._predict((observed_at, 32_000.0), (observed_at, 37_500.0))
        self.assertGreater(high - low, NUMERIC_TOLERANCE)

    def test_mft_weekday_noon(self) -> None:
        """MFT. Прогноз укладывается в допуск к известному измерению."""
        (prediction,) = self._predict(("2017-01-03T12:00:00", 33_168.60759))
        self.assertAlmostEqual(prediction, 33_751.89873, delta=800.0)
