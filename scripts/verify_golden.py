"""Проверка эталона v1 без загрузки модели, обучения и обращения к API."""

import argparse
import json
import math
import re
from datetime import datetime
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD_FIELDS = (
    "model_version",
    "data_version",
    "code_version",
    "model_sha256",
    "uv_lock_sha256",
)


def _object(raw: bytes, source: str) -> dict:
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{source}: {exc}") from exc
    if isinstance(value, dict):
        return value
    raise ValueError(f"{source}: ожидался JSON-объект")


def _check_hash(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    actual = sha256(raw).hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name}: ожидался SHA-256 {expected}, получен {actual}")
    return raw


def _ids(raw: bytes, name: str, *, inputs: bool) -> set[str]:
    field = "zone_1_power" if inputs else "prediction"
    fields = {"request_id", field}
    if inputs:
        fields.add("observed_at")
    seen = set()
    for number, line in enumerate(raw.splitlines(), 1):
        source = f"{name}:{number}"
        row = _object(line, source)
        if set(row) != fields:
            raise ValueError(f"{source}: неверный набор полей")
        key = row["request_id"]
        if not isinstance(key, str) or not 1 <= len(key) <= 128 or key in seen:
            raise ValueError(f"{source}: недопустимый или повторный request_id {key!r}")
        seen.add(key)
        value = row[field]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{source}: {field} должно быть конечным числом")
        if inputs:
            if value < 0:
                raise ValueError(f"{source}: отрицательная нагрузка")
            stamp = row["observed_at"]
            try:
                dt = datetime.fromisoformat(stamp)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{source}: неверное observed_at") from exc
            if (
                dt.tzinfo
                or dt.isoformat() != stamp
                or dt.minute % 10
                or dt.second
                or dt.microsecond
            ):
                raise ValueError(f"{source}: неверный формат или шаг observed_at")
    return seen


def verify_fixtures(root: Path) -> dict:
    """Проверить файлы из Git, в том числе в клоне без модели."""
    golden = root / "golden"
    manifest = _object((golden / "manifest.json").read_bytes(), "manifest.json")
    for field in ("model_version", "data_version"):
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            raise ValueError(f"manifest.json: неверное поле {field}")
    for field, length in (
        ("code_version", 40),
        ("model_sha256", 64),
        ("uv_lock_sha256", 64),
    ):
        value = manifest.get(field)
        if (
            not isinstance(value, str)
            or len(value) != length
            or not re.fullmatch("[0-9a-f]+", value)
        ):
            raise ValueError(f"manifest.json: неверное поле {field}")
    if manifest.get("abs_tol") != 1e-6:
        raise ValueError("manifest.json: ожидается abs_tol=1e-6")
    count = manifest.get("count")
    if type(count) is not int or count < 20:
        raise ValueError("manifest.json: требуется минимум 20 примеров")
    _check_hash(root / "uv.lock", manifest.get("runtime_lock_sha256", ""))
    ids = {}
    for kind in ("inputs", "expected"):
        path = golden / f"{kind}.jsonl"
        raw = _check_hash(path, manifest.get(f"{kind}_sha256", ""))
        ids[kind] = _ids(raw, path.name, inputs=kind == "inputs")
        if len(ids[kind]) != count:
            raise ValueError(
                f"{path.name}: ожидалось {count} записей, получено {len(ids[kind])}"
            )
    if diff := ids["inputs"] ^ ids["expected"]:
        raise ValueError(f"Не совпадают request_id: {sorted(diff)}")
    return manifest


def verify_bundle(root: Path) -> dict:
    """Сверить байты и метаданные с независимым манифестом из Git."""
    manifest = verify_fixtures(root)
    artifacts = root / "artifacts"
    _check_hash(artifacts / "model.joblib", manifest["model_sha256"])
    info = _object((artifacts / "build-info.json").read_bytes(), "build-info.json")
    for field in BUILD_FIELDS:
        if info.get(field) != manifest[field]:
            raise ValueError(f"build-info.json: {field} не совпадает с manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixtures-only", action="store_true", help="проверить только файлы из Git"
    )
    args = parser.parse_args()
    try:
        manifest = verify_fixtures(ROOT) if args.fixtures_only else verify_bundle(ROOT)
    except (OSError, ValueError, OverflowError) as exc:
        parser.exit(1, f"Проверка не пройдена: {exc}\n")
    status = (
        "модель не проверялась"
        if args.fixtures_only
        else "модель и метаданные совпадают"
    )
    print(
        f"Проверено пар: {manifest['count']}, допуск {manifest['abs_tol']}, {status}."
    )


if __name__ == "__main__":
    main()
