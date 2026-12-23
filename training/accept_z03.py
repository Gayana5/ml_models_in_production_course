"""Приёмка модели Z03. Запуск: python -m training.accept_z03."""

import logging
import sys
import unittest
from collections.abc import Callable
from pathlib import Path

from training.evaluate_holdout import STATUS_LABELS, Status
from training.evaluate_holdout import main as check_mae

LOGGER = logging.getLogger(__name__)
TESTS_DIR = Path(__file__).resolve().parents[1] / "tests"
REQUIRED_BEHAVIOR_TESTS = 3


def check_behavior() -> Status:
    suite = unittest.TestLoader().discover(
        str(TESTS_DIR), pattern="test_ridge_behavior.py"
    )
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    if result.failures:
        return Status.FAILED
    if not result.wasSuccessful() or result.skipped or result.expectedFailures:
        return Status.UNCONFIRMED
    if result.testsRun < REQUIRED_BEHAVIOR_TESTS:
        print(f"Требуется не менее {REQUIRED_BEHAVIOR_TESTS} поведенческих тестов.")
        return Status.UNCONFIRMED
    return Status.PASSED


def run_check(name: str, check: Callable[[], Status]) -> Status:
    print(f"\n{name}", flush=True)
    try:
        status = check()
    except Exception:
        LOGGER.exception("Ошибка проверки «%s»", name)
        status = Status.UNCONFIRMED
    print(f"{name} — {STATUS_LABELS[status]}.", flush=True)
    return status


def main() -> Status:
    behavior_status = run_check("Поведенческие тесты", check_behavior)
    mae_status = run_check("Проверка MAE", check_mae)
    statuses = (behavior_status, mae_status)

    if Status.FAILED in statuses:
        print("Итог Z03 — отказ в приёмке.")
        return Status.FAILED
    if Status.UNCONFIRMED in statuses:
        print("Итог Z03 — приёмка не подтверждена.")
        return Status.UNCONFIRMED
    print("Итог Z03 — модель принята.")
    return Status.PASSED


if __name__ == "__main__":
    raise SystemExit(main())
