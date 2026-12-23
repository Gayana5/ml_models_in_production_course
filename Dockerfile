FROM ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d AS uv
FROM python:3.14.2-slim@sha256:1a3c6dbfd2173971abba880c3cc2ec4643690901f6ad6742d0827bae6cefc925

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}"

COPY pyproject.toml uv.lock .python-version ./
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --python /usr/local/bin/python --link-mode=copy

COPY --chmod=0444 golden/v1/model.joblib golden/v1/build-info.json ./artifacts/
# Only the frozen Z03 bundle is eligible for this image.
RUN --mount=type=bind,source=golden/manifest.json,target=/tmp/manifest.json python - <<'PY'
import hashlib
import json
from pathlib import Path

info = json.loads(Path("artifacts/build-info.json").read_text())
reference = json.loads(Path("/tmp/manifest.json").read_text())
with open("artifacts/model.joblib", "rb") as f:
    model_hash = hashlib.file_digest(f, "sha256").hexdigest()
if model_hash != reference["model_sha256"]:
    raise SystemExit("model.joblib: unexpected Z03 artifact")
if model_hash != info["model_sha256"]:
    raise SystemExit("artifacts/model.joblib: SHA-256 mismatch with build-info.json")
# The original model predates the addition of API dependencies.
runtime_hash = hashlib.sha256(Path("uv.lock").read_bytes()).hexdigest()
if runtime_hash != reference["runtime_lock_sha256"]:
    raise SystemExit("uv.lock: runtime checksum mismatch")
for key in ("uv_lock_sha256", "code_version", "model_version", "data_version"):
    if info[key] != reference[key]:
        raise SystemExit(f"build-info.json: unexpected {key}")
PY

# joblib resolves the saved FunctionTransformer by this module path.
COPY --chmod=0444 training/__init__.py training/features.py ./training/
COPY --chmod=0444 service/*.py ./service/
RUN chmod 0755 artifacts training service

ARG VCS_REF=unknown
LABEL org.opencontainers.image.revision=$VCS_REF
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=120s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/ready', timeout=2).close()"]
CMD ["uvicorn", "service.http_service:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
