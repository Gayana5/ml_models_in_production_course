# Подготовка данных и обучение модели

Эта инструкция показывает, как получить данные Тетуана, обучить модель прогноза нагрузки зоны № 1 и проверить, что повторное обучение даёт те же прогнозы. Понадобятся [Git](https://git-scm.com/downloads) и [`uv`](https://docs.astral.sh/uv/getting-started/installation/).

## 1. Скопируйте репозиторий и установите зависимости

```bash
git clone --branch 'data&train' https://github.com/Gayana5/ml_models_in_production_course.git tetouan-ml
cd tetouan-ml
uv sync --locked
```

Если репозиторий уже скопирован и открыта ветка `data&train`, выполните только `uv sync --locked`. Все остальные команды запускайте из корня репозитория, где лежит `uv.lock`. `uv` создаст окружение `.venv` и при необходимости скачает Python 3.14.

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

[К описанию проекта](../README.md)
