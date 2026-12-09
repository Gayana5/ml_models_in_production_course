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
from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.joblib"))
BUILD_INFO_PATH = Path(os.getenv("BUILD_INFO_PATH", "artifacts/build-info.json"))


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observed_at: str = Field(description="Last observation timestamp without timezone")
    zone_1_power: float = Field(description="Zone 1 power consumption at observed_at")
    request_id: str | None = Field(default=None, min_length=1, max_length=128)

    @field_validator("observed_at")
    @classmethod
    def validate_observed_at(cls, value: str) -> str:
        try:
            parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%S")
        except ValueError as exc:
            raise ValueError(
                "observed_at must use YYYY-MM-DDTHH:MM:SS without a timezone"
            ) from exc

        if parsed.second != 0 or parsed.minute % 10 != 0:
            raise ValueError("observed_at must lie on the 10-minute grid")
        return value

    @field_validator("zone_1_power")
    @classmethod
    def validate_zone_1_power(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("zone_1_power must be finite")
        return value


class PredictResponse(BaseModel):
    request_id: str
    prediction: float
    model_version: str
    code_version: str
    data_version: str
    fallback_used: bool = False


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

    @app.post("/predict", response_model=PredictResponse)
    async def predict(payload: PredictRequest) -> PredictResponse:
        if not getattr(app.state, "ready", False):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="model unavailable",
            )

        request_id = payload.request_id or uuid.uuid4().hex
        features = pd.DataFrame(
            {
                "observed_at": [payload.observed_at],
                "zone_1_power": [payload.zone_1_power],
            }
        )

        try:
            raw_prediction = app.state.model.predict(features)
            prediction = float(raw_prediction[0])
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="model prediction failed",
            ) from exc

        if not math.isfinite(prediction):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="model returned a non-finite prediction",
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

        print(
            json.dumps(
                {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "request_id": request_id,
                    "model_version": response.model_version,
                    "code_version": response.code_version,
                    "data_version": response.data_version,
                    "http_status": status.HTTP_200_OK,
                    "prediction": response.prediction,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return response

    return app


app = create_app()
