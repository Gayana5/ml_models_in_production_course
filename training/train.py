"""Обучение модели v1. Запуск из корня: python -m training.train."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from training.features import build_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "model.joblib"
# Последние шесть полных недель обучающего периода d1.
VALIDATION_START = pd.Timestamp("2017-06-26")


def split_for_validation(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    observed_at = pd.to_datetime(train["observed_at"], format="%Y-%m-%dT%H:%M:%S")
    target_at = pd.to_datetime(train["target_at"], format="%Y-%m-%dT%H:%M:%S")
    if observed_at.isna().any() or target_at.isna().any():
        raise ValueError("В train.csv есть пары без времени наблюдения или цели")

    fit = train.loc[(observed_at < VALIDATION_START) & (target_at < VALIDATION_START)]
    validation = train.loc[observed_at >= VALIDATION_START]
    if fit.empty or validation.empty:
        raise ValueError(
            f"По границе {VALIDATION_START} одна из частей train.csv пуста"
        )
    return fit, validation


def main() -> None:
    manifest = json.loads((PROCESSED_DIR / "manifest.json").read_text(encoding="utf-8"))
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    expected_pairs = manifest["splits"]["train"]["pairs"]
    if len(train) != expected_pairs:
        raise ValueError(
            f"В train.csv {len(train)} пар, а в манифесте указано {expected_pairs}"
        )

    inputs = train[["observed_at", "zone_1_power"]]
    target = train["target_zone_1_power"]
    print(
        f"Данные {manifest['data_version']}: входы {inputs.shape}, цель {target.shape}",
        flush=True,
    )

    fit, validation = split_for_validation(train)
    dropped_pairs = len(train) - len(fit) - len(validation)
    print(
        f"Начало валидации: {VALIDATION_START:%Y-%m-%d %H:%M}. "
        f"Пар для обучения: {len(fit)}, для валидации: {len(validation)}, "
        f"пересекли границу: {dropped_pairs}.",
        flush=True,
    )

    validation_target = validation["target_zone_1_power"]
    baseline_predictions = validation["zone_1_power"]
    baseline_mae = mean_absolute_error(validation_target, baseline_predictions)
    print(f"MAE наивного прогноза на валидации: {baseline_mae:.4f}", flush=True)

    model = make_pipeline(
        FunctionTransformer(build_features),
        StandardScaler(),
        Ridge(alpha=1.0),
    )
    model.fit(inputs.loc[fit.index], target.loc[fit.index])
    ridge_predictions = model.predict(inputs.loc[validation.index])
    ridge_mae = mean_absolute_error(validation_target, ridge_predictions)
    print(f"MAE Ridge на валидации: {ridge_mae:.4f}", flush=True)
    print(
        f"Разница MAE (Ridge минус наивный прогноз): {ridge_mae - baseline_mae:+.4f}",
        flush=True,
    )

    model.fit(inputs, target)
    print(f"Финальная модель обучена на {len(inputs)} парах из train.csv.", flush=True)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_PATH.parent) as temp_dir:
        temp_model = Path(temp_dir) / MODEL_PATH.name
        joblib.dump(model, temp_model)
        temp_model.replace(MODEL_PATH)
    print(f"Модель сохранена в {MODEL_PATH.relative_to(PROJECT_ROOT)}.", flush=True)

    # TODO(24): @krevetka-is-afk Сохрани artifacts/build-info.json с model_version, code_version,
    # data_version, SHA-256 модели и uv.lock, версиями Python и библиотек,
    # параметрами и размером обучающей выборки.

    # TODO(25): @krevetka-is-afk Загрузи сохранённый Pipeline и сравни его прогноз с прогнозом
    # до сохранения на одинаковом допустимом входе.

    # TODO(26): @krevetka-is-afk Запиши команды подготовки данных и обучения для коллег.
    # Укажи, как проверить эквивалентность повторного обучения.

    raise NotImplementedError("Выполни TODO в training/train.py")


if __name__ == "__main__":
    main()
