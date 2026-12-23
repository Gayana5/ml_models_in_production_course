# Подготовка данных и обучение модели

Эта инструкция показывает, как получить данные Тетуана, обучить модель прогноза нагрузки зоны № 1 и проверить, что повторное обучение даёт те же прогнозы. Понадобятся [Git](https://git-scm.com/downloads) и [`uv`](https://docs.astral.sh/uv/getting-started/installation/).

## 1. Скопируйте репозиторий и установите зависимости

```bash
git clone --branch feature/docker-golden https://github.com/Gayana5/ml_models_in_production_course.git tetouan-ml
cd tetouan-ml
uv sync --locked
```

Если репозиторий уже открыт на проверяемой редакции, сохраните её и выполните только `uv sync --locked`. После объединения веток используйте выбранную командой редакцию вместо `feature/docker-golden`. Все остальные команды запускайте из корня репозитория, где лежит `uv.lock`. `uv` создаст окружение `.venv` и при необходимости скачает Python 3.14.

Для [проверки API с зафиксированной v1](../README.md#быстрая-проверка-v1-из-чистого-клона) шаги обучения не нужны.
Проводите обучение отдельно, поскольку оно перезапишет рабочую копию модели.

## 2. Подготовьте данные

```bash
uv run --locked python -m data.prepare
```

При первом запуске команда скачает исходный CSV из UCI и сверит его контрольную сумму. В папке `data/processed/` появятся `train.csv`, `holdout.csv`, `reserve.csv` и `manifest.json`. Для следующего шага нужны `train.csv` и `manifest.json`.

## 3. Обучите модель и сохраните первый результат

```bash
uv run --locked python -m training.train
```

В конце успешного запуска появится строка `Прогноз до сохранения и после загрузки совпал:` со значением прогноза. К этому моменту скрипт уже сохранил модель в `artifacts/model.joblib`, а версии и контрольные суммы записал в `artifacts/build-info.json`.

Скопируйте оба файла в отдельную папку, чтобы сохранить первый результат. Второй запуск перезапишет файлы в `artifacts/`.

```bash
mkdir -p artifacts/repro-first
cp artifacts/model.joblib artifacts/build-info.json artifacts/repro-first/
```

## 4. Повторите подготовку данных и обучение

В той же папке `tetouan-ml` повторите подготовку данных и обучение с той же версией кода и в том же окружении. Дождитесь строки о совпадении прогноза после загрузки модели.

```bash
uv run --locked python -m data.prepare
uv run --locked python -m training.train
```

Теперь модель первого запуска лежит в `artifacts/repro-first/model.joblib`, а модель второго запуска — в `artifacts/model.joblib`.

## 5. Сравните результаты двух запусков

Скопируйте в терминал весь блок. Он сверит контрольную сумму каждой модели с её `build-info.json` и передаст обеим моделям четыре одинаковых примера времени и нагрузки.

```bash
uv run --locked python - <<'PY'
import json
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

inputs = pd.DataFrame({
    "observed_at": [
        "2017-01-03T12:00:00",
        "2017-01-06T23:50:00",
        "2017-01-07T00:00:00",
        "2017-01-08T19:30:00",
    ],
    "zone_1_power": [32000.0, 26500.0, 25500.0, 45000.0],
})

predictions = []
for directory in (Path("artifacts/repro-first"), Path("artifacts")):
    model_path = directory / "model.joblib"
    info = json.loads((directory / "build-info.json").read_text(encoding="utf-8"))
    if sha256(model_path.read_bytes()).hexdigest() != info["model_sha256"]:
        raise SystemExit(f"Проверка не пройдена. SHA-256 не совпадает для {model_path}")
    predictions.append(joblib.load(model_path).predict(inputs))

first, second = predictions
if not (np.isfinite(first).all() and np.isfinite(second).all()):
    raise SystemExit("Проверка не пройдена. Есть прогнозы с NaN или бесконечностью.")
max_difference = float(np.max(np.abs(first - second)))
if max_difference > 1e-6:
    raise SystemExit(f"Проверка не пройдена. Разница {max_difference:.3g} превышает 1e-6.")
print(f"Проверка пройдена. Максимальная разница прогнозов = {max_difference:.3g}")
PY
```

При двух запусках в одном окружении получили такой результат.

```text
Проверка пройдена. Максимальная разница прогнозов = 0
```

Проверка тоже проходит, если прогнозы расходятся не более чем на `0.000001` (`1e-6`) в единицах нагрузки на каждом из четырёх примеров.

## 6. Выполните независимую приёмку Z03

Приёмка проверяет исходный SHA-256. Откройте отдельный чистый клон, выполните шаги 1 и 2 и скопируйте [исходную модель](../golden/README.md) вместе с метаданными. Результат шагов 3–5 может отличаться побитово.

```bash
mkdir -p artifacts &&
  { test -e artifacts/model.joblib || cp golden/v1/model.joblib artifacts/; } &&
  { test -e artifacts/build-info.json || cp golden/v1/build-info.json artifacts/; } &&
  uv run --locked python -m scripts.verify_golden
```

Первый прогон выполняйте после фиксации [критериев приёмки](../docs/z03-acceptance.md) в Git. Для запуска нужны
`data/processed/holdout.csv`, `data/processed/manifest.json`, `artifacts/model.joblib` и `artifacts/build-info.json`.

Из корня репозитория запустите:

```bash
uv run --locked python -m training.accept_z03
```

Команда сверяет версии и SHA-256 модели, выполняет три поведенческих теста и сравнивает MAE Ridge и наивного прогноза
на одних и тех же парах в целом, по будням и по выходным. Для каждого среза она выводит число пар и недель, значения
MAE, порог и статус проверки. В последней строке указан итог Z03.

В Bash или Zsh сразу после запуска выполните `echo $?`, чтобы увидеть код завершения.

| Код | Итог | Что означает |
| --- | --- | --- |
| `0` | Модель принята | Все обязательные пороги соблюдены, все поведенческие тесты прошли. |
| `1` | Отказ в приёмке | Хотя бы один обязательный порог нарушен или поведенческий тест выявил нарушение. |
| `2` | Приёмка не подтверждена | Проверка не завершилась достоверно, например из-за несовпадения SHA-256, отсутствия файла или малого среза. |

Если в одном блоке выявлено нарушение, а результат другого блока не подтверждён, итоговый код — `1`. Причины видны
в выводе соответствующих проверок.

## Проверка обучения с чистого клона для Z05

Для этого прогона из исходного CSV подготовили только обучающую выборку. Замер охватывает запуск обучения
с внутренней валидацией и сохранением модели.

Проверен коммит `34f2867` ветки `data&train`.
Python 3.14.2, uv 0.13.9 и scikit-learn 1.10.0. Зависимости установлены командой `uv sync --locked`.
Установка зависимостей и подготовка CSV были выполнены до того, как запустили таймер обучения.

| Проверка | Результат |
| --- | --- |
| Обучающих пар | 31 391 в каждом запуске |
| Первый запуск обучения | 38,95 с |
| Повторный запуск обучения | 2,56 с |
| Максимальная разница между запусками | 0 на 20 golden-входах |
| Максимальная разница с golden-эталоном | 0 на 20 golden-входах |

После повторной подготовки SHA-256 файла `train.csv` совпал. SHA-256 обеих сохранённых моделей также совпал —
`f180a1557a65687a0ea06db21939ced183240f54bc36d4a55b62e3e685927650`.

<details>
<summary>Команды проверочного прогона только на train</summary>

После установки зависимостей чистого клона из [шага 1](#1-скопируйте-репозиторий-и-установите-зависимости)
подготовьте обучающую выборку. Блок скачивает и сверяет исходный CSV и читает из него строки обучающего периода.

```bash
uv run --locked python - <<'PY'
import json
from pathlib import Path

import pandas as pd

from data.prepare import DATA_URL, EXPECTED_SHA256, HOLDOUT_START, build_pairs, get_data

first_at = pd.Timestamp("2017-01-01")
expected_time = pd.date_range(first_at, HOLDOUT_START, freq="10min", inclusive="left")
train = pd.read_csv(
    get_data(),
    usecols=["DateTime", "Zone 1 Power Consumption"],
    nrows=len(expected_time),
)
train["DateTime"] = pd.to_datetime(train["DateTime"], format="%m/%d/%Y %H:%M")
train = train.sort_values("DateTime").reset_index(drop=True)
if len(train) != len(expected_time) or not (train["DateTime"] == expected_time).all():
    raise SystemExit("В исходном CSV нарушена десятиминутная сетка обучающего периода.")

pairs = build_pairs(train)
directory = Path("data/processed")
directory.mkdir(parents=True, exist_ok=True)
pairs.to_csv(directory / "train.csv", index=False, date_format="%Y-%m-%dT%H:%M:%S")
manifest_path = directory / "manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
manifest.update(data_version="d1", source_url=DATA_URL, source_sha256=EXPECTED_SHA256)
manifest.setdefault("splits", {})["train"] = {
    "file": "train.csv",
    "first_source_at": train["DateTime"].iloc[0].isoformat(),
    "last_source_at": train["DateTime"].iloc[-1].isoformat(),
    "source_rows": len(train),
    "pairs": len(pairs),
}
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(f"Подготовлено пар: {len(pairs)}")
PY
```

Замерьте первый запуск и сохраните модель отдельно.

```bash
/usr/bin/time -p uv run --locked python -m training.train
mkdir -p artifacts/repro-first
cp artifacts/model.joblib artifacts/build-info.json artifacts/repro-first/
```

Повторите подготовку обучающей выборки из первого блока и снова запустите
`/usr/bin/time -p uv run --locked python -m training.train`. В выводе `real` — время в секундах.

Для сверки повторного обучения на 20 golden-входах выполните:

```bash
uv run --locked python - <<'PY'
import json
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

inputs = pd.DataFrame(
    json.loads(line)
    for line in Path("golden/inputs.jsonl").read_text(encoding="utf-8").splitlines()
)
expected = {
    row["request_id"]: row["prediction"]
    for row in map(
        json.loads,
        Path("golden/expected.jsonl").read_text(encoding="utf-8").splitlines(),
    )
}
reference = inputs["request_id"].map(expected).to_numpy(dtype=float)
features = inputs[["observed_at", "zone_1_power"]]
lock_sha256 = sha256(Path("uv.lock").read_bytes()).hexdigest()

predictions = []
for directory in (Path("artifacts/repro-first"), Path("artifacts")):
    model_path = directory / "model.joblib"
    info = json.loads((directory / "build-info.json").read_text(encoding="utf-8"))
    if sha256(model_path.read_bytes()).hexdigest() != info["model_sha256"]:
        raise SystemExit(f"SHA-256 не совпадает для {model_path}.")
    if info["uv_lock_sha256"] != lock_sha256:
        raise SystemExit(f"Модель {model_path} обучали с другим uv.lock.")
    predictions.append(joblib.load(model_path).predict(features))

first, second = predictions
if not all(np.isfinite(values).all() for values in (first, second, reference)):
    raise SystemExit("В прогнозах есть NaN, бесконечность или пропущенные эталоны.")

repeat_difference = float(np.max(np.abs(first - second)))
reference_difference = max(
    float(np.max(np.abs(first - reference))),
    float(np.max(np.abs(second - reference))),
)
print(f"Число проверенных входов: {len(inputs)}")
print(f"Максимальная разница между запусками: {repeat_difference:.6g}")
print(f"Максимальная разница с golden-эталоном: {reference_difference:.6g}")
if max(repeat_difference, reference_difference) > 1e-6:
    raise SystemExit("Проверка не пройдена. Разница превышает 1e-6.")
print("Проверка пройдена.")
PY
```

</details>

[К описанию проекта](../README.md)
