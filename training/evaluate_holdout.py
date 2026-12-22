"""Оценка зафиксированной модели Z03. Запуск: python -m training.evaluate_holdout."""

import json
import sys
from enum import IntEnum
from hashlib import sha256
from io import BytesIO

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

from data.prepare import HOLDOUT_START, RESERVE_START
from training.baseline import predict_last_observation
from training.train import BUILD_INFO_PATH, MODEL_PATH, PROCESSED_DIR

# Условия из docs/z03-acceptance.md.
DATA_VERSION = "d1"
MODEL_VERSION = "v1"
MODEL_SHA256 = "f180a1557a65687a0ea06db21939ced183240f54bc36d4a55b62e3e685927650"
HOLDOUT_PAIRS = 10_079
MAX_MAE_RATIO = 0.99
MIN_SLICE_PAIRS = 576
MIN_SLICE_WEEKS = 3


class Status(IntEnum):
    PASSED = 0
    FAILED = 1
    UNCONFIRMED = 2


STATUS_LABELS = {
    Status.PASSED: "выполнено",
    Status.FAILED: "не выполнено",
    Status.UNCONFIRMED: "не подтверждено",
}


def load_candidate(build_model_sha256: str) -> Pipeline:
    model_bytes = MODEL_PATH.read_bytes()
    actual_sha256 = sha256(model_bytes).hexdigest()
    if actual_sha256 != build_model_sha256:
        raise ValueError(
            f"SHA-256 модели не совпадает с build-info.json: "
            f"ожидалось {build_model_sha256}, получено {actual_sha256}"
        )
    if actual_sha256 != MODEL_SHA256:
        raise ValueError(
            f"SHA-256 модели не совпадает с критериями Z03: "
            f"ожидалось {MODEL_SHA256}, получено {actual_sha256}"
        )
    model = joblib.load(BytesIO(model_bytes))
    if not isinstance(model, Pipeline):
        raise TypeError("В model.joblib должен быть сохранён Pipeline")
    return model


def report_mae(
    name: str, pairs: pd.DataFrame, *, min_pairs: int = 1, min_weeks: int = 1
) -> Status:
    calendar = pairs["target_at"].dt.isocalendar()
    week_count = len(calendar[["year", "week"]].drop_duplicates())
    print(f"{name}: пар {len(pairs)}, календарных недель {week_count}.")
    if pairs.empty:
        print("MAE не рассчитана. Условие не подтверждено: в срезе нет пар.")
        return Status.UNCONFIRMED

    naive_mae = mean_absolute_error(pairs["actual"], pairs["naive"])
    ridge_mae = mean_absolute_error(pairs["actual"], pairs["ridge"])
    limit = MAX_MAE_RATIO * naive_mae
    print(f"MAE наивного прогноза: {naive_mae:.4f}, MAE Ridge: {ridge_mae:.4f}.")
    print(f"Порог MAE Ridge: {limit:.4f} при положительной MAE наивного прогноза.")

    if len(pairs) < min_pairs or week_count < min_weeks:
        print(
            f"Условие не подтверждено: требуется не менее {min_pairs} пар "
            f"и {min_weeks} календарных недель. MAE приведена для диагностики."
        )
        return Status.UNCONFIRMED

    status = Status.PASSED if naive_mae > 0 and ridge_mae <= limit else Status.FAILED
    print(f"Условие {STATUS_LABELS[status]}.")
    return status


def evaluate_holdout(holdout: pd.DataFrame, model: Pipeline) -> Status:
    observed_at = pd.to_datetime(holdout["observed_at"], format="%Y-%m-%dT%H:%M:%S")
    target_at = pd.to_datetime(holdout["target_at"], format="%Y-%m-%dT%H:%M:%S")
    valid_time = (
        (observed_at >= HOLDOUT_START)
        & (target_at < RESERVE_START)
        & (target_at - observed_at).eq(pd.Timedelta(minutes=10))
    )
    if not valid_time.all() or observed_at.duplicated().any():
        raise ValueError(
            "В holdout.csv нарушены границы, горизонт или уникальность пар"
        )

    inputs = holdout[["observed_at", "zone_1_power"]]
    scored = pd.DataFrame(
        {
            "target_at": target_at,
            "actual": holdout["target_zone_1_power"],
            "naive": predict_last_observation(inputs),
            "ridge": model.predict(inputs),
        }
    )
    weekdays = target_at.dt.day_of_week < 5
    statuses = (
        report_mae("Вся выборка", scored),
        report_mae(
            "Будни",
            scored.loc[weekdays],
            min_pairs=MIN_SLICE_PAIRS,
            min_weeks=MIN_SLICE_WEEKS,
        ),
        report_mae(
            "Выходные",
            scored.loc[~weekdays],
            min_pairs=MIN_SLICE_PAIRS,
            min_weeks=MIN_SLICE_WEEKS,
        ),
    )
    if Status.FAILED in statuses:
        return Status.FAILED
    return max(statuses)


def main() -> int:
    try:
        manifest = json.loads(
            (PROCESSED_DIR / "manifest.json").read_text(encoding="utf-8")
        )
        build_info = json.loads(BUILD_INFO_PATH.read_text(encoding="utf-8"))
        if (
            manifest["data_version"] != DATA_VERSION
            or build_info["data_version"] != DATA_VERSION
        ):
            raise ValueError(
                f"Манифест и модель должны относиться к версии данных {DATA_VERSION}"
            )
        if build_info["model_version"] != MODEL_VERSION:
            raise ValueError(f"Для приёмки требуется версия модели {MODEL_VERSION}")

        expected_pairs = manifest["splits"]["holdout"]["pairs"]
        if expected_pairs != HOLDOUT_PAIRS:
            raise ValueError(
                f"В манифесте указано {expected_pairs} пар, в критериях Z03 — {HOLDOUT_PAIRS}"
            )
        model = load_candidate(build_info["model_sha256"])
        holdout = pd.read_csv(PROCESSED_DIR / "holdout.csv")
        if len(holdout) != expected_pairs:
            raise ValueError(
                f"В holdout.csv {len(holdout)} пар, в манифесте — {expected_pairs}"
            )

        print(f"Данные {DATA_VERSION}, модель {MODEL_VERSION}, SHA-256 {MODEL_SHA256}.")
        status = evaluate_holdout(holdout, model)
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"Оценка не подтверждена: {error}", file=sys.stderr)
        return Status.UNCONFIRMED

    print(f"Итог по MAE: {STATUS_LABELS[status]}.")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
