"""FastAPI application for model inference."""

from __future__ import annotations

import json
import math
import os
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
BUILD_INFO_PATH = Path(os.getenv("BUILD_INFO_PATH", "artifacts/build-info.json"))


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observed_at: str = Field(description="Last observation timestamp without timezone")
    zone_1_power: float = Field(
        strict=True,
        ge=0,
        allow_inf_nan=False,
        description="Zone 1 power consumption at observed_at",
    )
    request_id: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("observed_at")
    @classmethod
    def validate_observed_at(cls, value: str) -> str:
        try:
            parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%S")
            if parsed.isoformat() != value:
                raise ValueError
        except ValueError as exc:
            raise ValueError(
                "observed_at must use YYYY-MM-DDTHH:MM:SS without a timezone"
            ) from exc

        if parsed.second != 0 or parsed.minute % 10 != 0:
            raise ValueError("observed_at must lie on the 10-minute grid")
        return value


class PredictResponse(BaseModel):
    request_id: str
    prediction: float
    model_version: str
    code_version: str
    data_version: str
    fallback_used: bool = False


class PredictionError(BaseModel):
    request_id: str
    detail: str


def _log_prediction(
    app: FastAPI, request_id: str, http_status: int, **result: Any
) -> None:
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "request_id": request_id,
        **getattr(app.state, "build_info", {}),
        "http_status": http_status,
        **result,
    }
    print(json.dumps(record, allow_nan=False), flush=True)


def _reject(app: FastAPI, request_id: str, code: int, detail: str) -> JSONResponse:
    _log_prediction(app, request_id, code, detail=detail)
    error = PredictionError(request_id=request_id, detail=detail)
    return JSONResponse(status_code=code, content=error.model_dump())


def _read_build_info(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Build info must be a JSON object: {path}")
    return value


def _version(build_info: dict[str, Any], key: str) -> str:
    value = build_info.get(key)
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"Missing string field {key!r} in build info")
    return value


def _load_model(model_path: Path) -> Any:
    if not model_path.is_file():
        raise RuntimeError(f"Model artifact not found: {model_path}")
    return joblib.load(model_path)


def create_app(
    model: Any | None = None,
    build_info: dict[str, Any] | None = None,
    model_path: Path = MODEL_PATH,
    build_info_path: Path = BUILD_INFO_PATH,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        loaded_info = (
            build_info if build_info is not None else _read_build_info(build_info_path)
        )
        app.state.build_info = {
            key: _version(loaded_info, key)
            for key in ("model_version", "code_version", "data_version")
        }
        app.state.model = model if model is not None else _load_model(model_path)
        app.state.ready = True
        yield

    app = FastAPI(title="Tetouan power consumption predictor", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_input(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        body = exc.body if isinstance(exc.body, dict) else {}
        request_id = body.get("request_id")
        errors = exc.errors()
        if not request_id or any(
            err["loc"] == ("body", "request_id") for err in errors
        ):
            request_id = uuid.uuid4().hex

        # Не копируем input и ctx: там могут быть весь запрос, NaN или исключения.
        reasons = []
        for error in errors:
            location = ".".join(map(str, error["loc"])) or "body"
            reasons.append(f"{location}: {error['msg']}")
        return _reject(request.app, request_id, 422, "; ".join(reasons))

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> JSONResponse:
        if not getattr(app.state, "ready", False):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="not ready",
            )
        return JSONResponse({"status": "ready", "model_loaded": True})

    @app.post(
        "/predict",
        response_model=PredictResponse,
        responses={code: {"model": PredictionError} for code in (422, 500, 503)},
    )
    async def predict(payload: PredictRequest) -> PredictResponse | JSONResponse:
        request_id = payload.request_id or uuid.uuid4().hex
        if not getattr(app.state, "ready", False):
            return _reject(app, request_id, 503, "model unavailable")

        features = pd.DataFrame(
            {
                "observed_at": [payload.observed_at],
                "zone_1_power": [payload.zone_1_power],
            }
        )

        try:
            raw_prediction = app.state.model.predict(features)
            prediction = float(raw_prediction[0])
        # Любой сбой стороннего конвейера должен дать один и тот же безопасный ответ.
        except Exception:  # noqa: BLE001
            return _reject(app, request_id, 500, "model prediction failed")

        if not math.isfinite(prediction):
            return _reject(
                app, request_id, 500, "model returned a non-finite prediction"
            )

        info = app.state.build_info
        response = PredictResponse(
            request_id=request_id,
            prediction=prediction,
            model_version=info["model_version"],
            code_version=info["code_version"],
            data_version=info["data_version"],
            fallback_used=False,
        )

        _log_prediction(
            app, request_id, 200, prediction=prediction, fallback_used=False
        )
        return response

    return app


app = create_app()
