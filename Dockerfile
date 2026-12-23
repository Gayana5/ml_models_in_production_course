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

COPY --chmod=0444 artifacts/model.joblib artifacts/build-info.json ./artifacts/
# Check the local bundle before deserialization. Release identity is checked separately.
RUN python - <<'PY'
import hashlib
import json
from pathlib import Path

info = json.loads(Path("artifacts/build-info.json").read_text())
for path, key in [("artifacts/model.joblib", "model_sha256"), ("uv.lock", "uv_lock_sha256")]:
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != info[key]:
            raise SystemExit(f"{path}: SHA-256 mismatch with build-info.json")
PY

# joblib resolves the saved FunctionTransformer by this module path.
COPY --chmod=0444 training/__init__.py training/features.py ./training/
COPY --chmod=0444 service/*.py ./service/

ARG VCS_REF=unknown
LABEL org.opencontainers.image.revision=$VCS_REF
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/ready', timeout=2).close()"]
CMD ["uvicorn", "service.http_service:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
