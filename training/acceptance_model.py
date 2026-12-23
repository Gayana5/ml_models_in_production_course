"""Загрузка зафиксированного конвейера для проверок Z03."""

import json
from hashlib import sha256
from io import BytesIO

import joblib
from sklearn.pipeline import Pipeline

from training.train import BUILD_INFO_PATH, MODEL_PATH

# Версии и SHA-256 из docs/z03-acceptance.md.
DATA_VERSION = "d1"
MODEL_VERSION = "v1"
MODEL_SHA256 = "f180a1557a65687a0ea06db21939ced183240f54bc36d4a55b62e3e685927650"


def load_candidate() -> Pipeline:
    build_info = json.loads(BUILD_INFO_PATH.read_text(encoding="utf-8"))
    if build_info["data_version"] != DATA_VERSION:
        raise ValueError(f"Модель должна относиться к версии данных {DATA_VERSION}")
    if build_info["model_version"] != MODEL_VERSION:
        raise ValueError(f"Для приёмки требуется версия модели {MODEL_VERSION}")

    model_bytes = MODEL_PATH.read_bytes()
    actual_sha256 = sha256(model_bytes).hexdigest()
    build_model_sha256 = build_info["model_sha256"]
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
