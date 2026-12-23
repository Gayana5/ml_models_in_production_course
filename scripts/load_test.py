"""HTTP-проверка эталона и нагрузочный эксперимент Z05 для локального сервиса."""

import argparse
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from uuid import uuid4

from scripts.check_http_golden import validate_response, wait_ready
from scripts.verify_golden import ROOT, verify_bundle

RATES = (5, 20, 40)
TARGET_RPS = 20
WARMUP = 15
DURATION = 60
TIMEOUT = 1.0
MAX_P95_MS = 150
MAX_ERROR_RATE = 0.005


def read_rows(name):
    lines = (ROOT / "golden" / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def send(port, payload):
    """Вернуть задержку до последнего байта, причину ошибки и ответ."""
    connection = HTTPConnection("127.0.0.1", port, timeout=TIMEOUT)
    body = json.dumps(payload).encode()
    start = time.perf_counter()
    try:
        connection.request(
            "POST", "/predict", body, {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        raw = response.read()
        elapsed = time.perf_counter() - start
        if elapsed > TIMEOUT:
            return None, "timeout", None
        if response.status != 200:
            return None, f"http_{response.status}", None
        result = json.loads(raw)
    except TimeoutError:
        return None, "timeout", None
    except (OSError, HTTPException, ValueError) as exc:
        return None, type(exc).__name__, None
    finally:
        connection.close()

    if (
        not isinstance(result, dict)
        or result.get("request_id") != payload["request_id"]
    ):
        return None, "invalid_response", None
    prediction = result.get("prediction")
    if type(prediction) not in (int, float) or not math.isfinite(prediction):
        return None, "invalid_prediction", None
    return elapsed * 1000, None, result


def check_service(port, rows):
    manifest = verify_bundle(ROOT)
    wait_ready(port, 120)
    versions = {
        key: manifest[key] for key in ("model_version", "code_version", "data_version")
    }
    expected = {row["request_id"]: row for row in read_rows("expected.jsonl")}
    if len(rows) != len(expected) or {row["request_id"] for row in rows} != set(
        expected
    ):
        raise ValueError("Набор запросов не соответствует эталону")
    differences = []
    for row in rows:
        request_id = row["request_id"]
        _, error, result = send(port, row)
        if error or result is None:
            raise RuntimeError(f"{request_id}: {error}")
        target = expected[request_id]
        try:
            validate_response(row, target, result, manifest)
        except ValueError as exc:
            raise ValueError(f"{request_id}: {exc}") from exc
        differences.append(abs(result["prediction"] - target["prediction"]))
    return {
        **versions,
        "model_sha256": manifest["model_sha256"],
        "matched": len(rows),
        "max_abs_error": max(differences),
    }


def run_level(port, rows, rate, run_id):
    # Прогрев и замер идут непрерывно. Следующий запрос не ждёт ответа на предыдущий.
    prefix = f"z05-{run_id}-{rate}rps"
    pending = []

    def send_in_slot(payload, deadline):
        # При занятых потоках не догоняем расписание пачкой запоздавших запросов.
        if time.perf_counter() >= deadline:
            return None
        return send(port, payload)

    with ThreadPoolExecutor(max_workers=48) as pool:
        start = time.perf_counter()
        for index in range((WARMUP + DURATION) * rate):
            due = start + index / rate
            delay = due - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            payload = {**rows[index % len(rows)], "request_id": f"{prefix}-{index:06d}"}
            future = pool.submit(send_in_slot, payload, due + 1 / rate)
            if index >= WARMUP * rate:
                pending.append(future)
        time.sleep(max(0, start + WARMUP + DURATION - time.perf_counter()))

    latencies = []
    errors = Counter()
    for future in pending:
        result = future.result()
        if result is None:
            continue
        latency, error, _ = result
        if error:
            errors[error] += 1
        else:
            latencies.append(latency)
    latencies.sort()

    def percentile(q):
        return latencies[math.ceil(q * len(latencies)) - 1] if latencies else None

    sent = len(latencies) + errors.total()
    p95 = percentile(0.95)
    error_rate = errors.total() / sent if sent else None
    if sent < DURATION * rate or error_rate is None:
        verdict = "unconfirmed"
    elif p95 is None or p95 > MAX_P95_MS or error_rate > MAX_ERROR_RATE:
        verdict = "failed"
    else:
        verdict = "passed"
    return {
        "planned_rps": rate,
        "actual_rps": sent / DURATION,
        "sent": sent,
        "missed": DURATION * rate - sent,
        "success": len(latencies),
        "errors": dict(errors),
        "error_rate": error_rate,
        "p50_ms": percentile(0.50),
        "p95_ms": p95,
        "budget": verdict,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8084)
    parser.add_argument(
        "--check-only", action="store_true", help="Только готовность и эталон"
    )
    parser.add_argument("--output", type=Path, help="Сохранить сводку в JSON")
    args = parser.parse_args()
    rows = read_rows("inputs.jsonl")
    run_id = uuid4().hex[:8]
    report = {
        "started_utc": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "port": args.port,
        "service": check_service(args.port, rows),
    }
    print(json.dumps(report), flush=True)
    levels = []
    if not args.check_only:
        report.update(
            warmup_seconds=WARMUP,
            duration_seconds=DURATION,
            timeout_seconds=TIMEOUT,
            levels=levels,
        )
        for rate in RATES:
            level = run_level(args.port, rows, rate, run_id)
            levels.append(level)
            print(json.dumps(level), flush=True)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if any(
        level["planned_rps"] == TARGET_RPS and level["budget"] != "passed"
        for level in levels
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
