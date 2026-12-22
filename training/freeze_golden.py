"""Фиксация контрольных прогнозов. Запуск: python -m training.freeze_golden."""

import json
from hashlib import sha256
from pathlib import Path

ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"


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

    # TODO(29): @krevetka-is-afk Посчитай прогнозы из сохранённого Pipeline до HTTP-прогона.
    # Запиши request_id и prediction в golden/expected.jsonl отдельной командой.

    # TODO(30): @krevetka-is-afk Передай автору HTTP-теста оба файла, версию и SHA-256 модели.
    # Заранее согласуйте числовой допуск с учётом округления в API.

    raise NotImplementedError("Выполни TODO в training/freeze_golden.py")


if __name__ == "__main__":
    main()
