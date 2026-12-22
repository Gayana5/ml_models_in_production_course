"""Фиксация контрольных прогнозов. Запуск: python -m training.freeze_golden."""

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
GOLDEN_DIR = PROJECT_ROOT / "golden"


def main() -> None:
    model_path = ARTIFACTS_DIR / "model.joblib"
    build_info_path = ARTIFACTS_DIR / "build-info.json"
    build_info = json.loads(build_info_path.read_text(encoding="utf-8"))
    expected_sha256 = build_info["model_sha256"]
    model_bytes = model_path.read_bytes()
    actual_sha256 = sha256(model_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 файла {model_path.name} не совпадает со значением "
            f"в {build_info_path.name}. Ожидалось {expected_sha256!r}, "
            f"получено {actual_sha256}."
        )
    print("SHA-256 модели совпадает со значением в build-info.json.", flush=True)

    model = joblib.load(BytesIO(model_bytes))
    expected_lines = []
    with (GOLDEN_DIR / "inputs.jsonl").open(encoding="utf-8") as inputs:
        for line in inputs:
            request = json.loads(line)
            features = pd.DataFrame(
                {
                    "observed_at": [request["observed_at"]],
                    "zone_1_power": [request["zone_1_power"]],
                }
            )
            prediction = float(model.predict(features)[0])
            expected = {"request_id": request["request_id"], "prediction": prediction}
            expected_lines.append(json.dumps(expected, allow_nan=False) + "\n")

    expected_path = GOLDEN_DIR / "expected.jsonl"
    with TemporaryDirectory(dir=GOLDEN_DIR) as temp_dir:
        temp_expected = Path(temp_dir) / expected_path.name
        temp_expected.write_text("".join(expected_lines), encoding="utf-8")
        temp_expected.replace(expected_path)
    print(
        f"Количество прогнозов в {expected_path.relative_to(PROJECT_ROOT)} – {len(expected_lines)}.",
        flush=True,
    )

    # TODO(30): @krevetka-is-afk Передай автору HTTP-теста оба файла, версию и SHA-256 модели.
    # Заранее согласуйте числовой допуск с учётом округления в API.

    raise NotImplementedError("Выполни TODO в training/freeze_golden.py")


if __name__ == "__main__":
    main()
