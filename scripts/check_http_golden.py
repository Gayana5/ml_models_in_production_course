"""Независимая HTTP-проверка образа v1 по сохранённым прогнозам."""

import argparse
import json
import math
import subprocess
import sys
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from scripts.verify_golden import ROOT, verify_bundle

REQUEST_ERRORS = (OSError, HTTPException, ValueError, OverflowError)


def docker(*args: str) -> str:
    return subprocess.check_output(["docker", *args], text=True, timeout=60).strip()


def check_container_files(cid: str, manifest: dict) -> None:
    """Сверить файлы остановленного контейнера до первого запуска модели."""
    with TemporaryDirectory() as tmp:
        for name, digest in (
            ("artifacts/model.joblib", manifest["model_sha256"]),
            (
                "artifacts/build-info.json",
                sha256((ROOT / "artifacts/build-info.json").read_bytes()).hexdigest(),
            ),
            ("uv.lock", manifest["runtime_lock_sha256"]),
        ):
            target = Path(tmp) / Path(name).name
            docker("cp", f"{cid}:/app/{name}", str(target))
            if sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f"{name}: контрольная сумма в образе не совпала")


@contextmanager
def running_container(image: str, manifest: dict):
    image_id = docker("image", "inspect", "--format", "{{.Id}}", image)
    print(f"Образ {image_id}", flush=True)
    cid = docker(
        "create",
        "--read-only",
        "--cpus=1",
        "--memory=1g",
        "-p",
        "127.0.0.1::8000",
        image_id,
    )
    try:
        check_container_files(cid, manifest)
        docker("start", cid)
        # Docker Desktop can briefly report an empty mapping after start.
        for _ in range(20):
            address = docker("port", cid, "8000/tcp")
            if address.startswith("127.0.0.1:"):
                yield int(address.split(":")[1])
                return
            sleep(0.25)
        raise RuntimeError(f"Docker не опубликовал порт 8000/tcp: {address!r}")
    finally:
        docker("rm", "-f", cid)


def fetch(port: int, path: str, body: bytes | None = None, timeout: float = 5) -> dict:
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"{path}: ожидался HTTP 200, получен {response.status}")
        data = json.loads(response.read())
        if isinstance(data, dict):
            return data
        raise ValueError(f"{path}: ожидался JSON-объект")
    finally:
        conn.close()


def wait_ready(port: int, timeout: float) -> None:
    deadline = monotonic() + timeout
    while True:
        try:
            status = fetch(
                port, "/ready", timeout=min(5, max(0.01, deadline - monotonic()))
            )
            if status.get("status") == "ready" and status.get("model_loaded") is True:
                return
            reason = repr(status)
        except REQUEST_ERRORS as exc:
            reason = str(exc)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(f"/ready: сервис не готов за {timeout} с. {reason}")
        sleep(min(0.5, remaining))


def validate_response(
    request: dict, expected: dict, actual: dict, manifest: dict
) -> None:
    checks = {
        "request_id": request["request_id"],
        "model_version": manifest["model_version"],
        "code_version": manifest["code_version"],
        "data_version": manifest["data_version"],
        "fallback_used": False,
    }
    for field, required in checks.items():
        value = actual.get(field)
        if type(value) is not type(required) or value != required:
            raise ValueError(f"{field}: ожидалось {required!r}, получено {value!r}")
    pred = actual.get("prediction")
    target = expected["prediction"]
    if (
        not isinstance(pred, (int, float))
        or isinstance(pred, bool)
        or not math.isfinite(pred)
        or abs(pred - target) > manifest["abs_tol"]
    ):
        raise ValueError(
            f"prediction: ожидалось {target} ± {manifest['abs_tol']}, получено {pred!r}"
        )


def check_predictions(port: int, manifest: dict) -> int:
    golden = ROOT / "golden"
    rows = (golden / "expected.jsonl").read_bytes().splitlines()
    expected = {row["request_id"]: row for row in map(json.loads, rows)}
    errors = []
    for line in (golden / "inputs.jsonl").read_bytes().splitlines():
        request = json.loads(line)
        key = request["request_id"]
        try:
            actual = fetch(port, "/predict", line)
            validate_response(request, expected[key], actual, manifest)
            errors.append(abs(actual["prediction"] - expected[key]["prediction"]))
        except REQUEST_ERRORS as exc:
            print(f"{key}: {type(exc).__name__}: {exc}")
    count = manifest["count"]
    print(
        f"Совпало {len(errors)}/{count}. Максимальная абсолютная ошибка среди совпадений: {max(errors, default=None)}"
    )
    return int(len(errors) != count)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="tetouan:v1")
    parser.add_argument(
        "--startup-timeout", type=int, default=120, help="ожидание готовности, с"
    )
    args = parser.parse_args()
    if args.startup_timeout <= 0:
        parser.error("--startup-timeout должен быть положительным")
    try:
        manifest = verify_bundle(ROOT)
        with running_container(args.image, manifest) as port:
            wait_ready(port, args.startup_timeout)
            return check_predictions(port, manifest)
    except (
        OSError,
        ValueError,
        OverflowError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Проверка не завершена: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
