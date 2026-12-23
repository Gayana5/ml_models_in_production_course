# Прогноз потребления электроэнергии в Тетуане

Командный проект по курсу «Запуск ML моделей в промышленной среде», тема № 9. [Описание датасета UCI](https://archive.ics.uci.edu/dataset/849/power%2Bconsumption%2Bof%2Btetouan%2Bcity)
Модель прогнозирует потребление электроэнергии в зоне № 1 Тетуана на 10 минут вперёд по времени и значению последнего измерения.

## Быстрая проверка v1 из чистого клона

Откройте ветку с этим README. Для проверки нужны Git, uv, Docker с BuildKit и Bash или Zsh.
Выполните из корня свежего клона. Установка зависимостей при первом запуске требует сети.
Набор данных и повторное обучение для проверки API не нужны.

```bash
uv sync --locked
mkdir -p artifacts
cp -n golden/v1/model.joblib golden/v1/build-info.json artifacts/
uv run --locked python -m scripts.verify_golden &&
  docker build --build-arg VCS_REF="$(git rev-parse HEAD)" -t tetouan:v1 . &&
  uv run --locked python -m scripts.check_http_golden --image tetouan:v1
```

Ожидается `Совпало 20/20` и код выхода 0. [Фактический прогон и журнал](experiments/reports/docker-golden.md).
Команда `cp -n` сохраняет существующие файлы. Если в `artifacts/` уже другая модель, откройте
чистый клон или отдельное рабочее дерево. Загружайте joblib только из доверенной копии проекта.

## Документация проекта

- [Подготовка данных, обучение и проверка воспроизводимости](data/README.md)
- [Постановка задачи и черновик входного контракта](docs/model-inputs.md)
- [Запуск HTTP-сервиса и контракт API](docs/http-contract.md)
- [Проверки Z04 и примеры журналов](docs/z04-http-tests.md)
- [План и результаты измерений Z05](docs/z05-load-test.md)
- [Решение о выпуске v1](docs/release-decision.md)

## Нагрузочный эксперимент Z05

Из корня проекта выполните `uv sync --locked`. Для сборки нужны согласованные
`artifacts/model.joblib` и `artifacts/build-info.json` из [шага 3](data/README.md).
Используйте те же два файла на стороне клиента. Порт 8084 должен быть свободен.

```bash
docker build -f scripts/Dockerfile.z05 -t tetouan-z05 .
docker run --rm -d --name tetouan-z05 --cpus=1 --memory=1g -p 127.0.0.1:8084:8000 tetouan-z05
docker inspect --format '{{.Image}} {{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}' tetouan-z05
docker exec tetouan-z05 sha256sum artifacts/model.joblib uv.lock service/http_service.py
```

После запуска Uvicorn проверьте готовность и совпадение прогнозов. Для дополнительного
HTTP-теста Z03 задайте адрес сервиса в PowerShell. Тест меняет только `request_id`
и сравнивает два прогноза с абсолютным допуском `1e-6`.

```powershell
uv run --locked python -m scripts.load_test --port 8084 --check-only
$env:SERVICE_URL = "http://127.0.0.1:8084"
uv run --locked python -m unittest discover -s tests -p test_http_request_id.py -v
```

Полный прогон занимает около четырёх минут. В начале клиент повторяет проверку эталона.
Сохраните сводку и идентификатор образа вместе с параметрами запуска.
Сверьте их с [отчётом Docker](experiments/reports/z05-docker.json).

```bash
uv run --locked python -m scripts.load_test --port 8084 --output experiments/reports/z05-run.json
docker logs --tail 10 tetouan-z05
docker stop tetouan-z05
```

## Проверка входа и отказов Z04

Из корня проекта выполните:

```bash
uv sync --locked
uv run --locked python -m unittest discover -s tests -p test_z04_http.py -v
uv run --locked python -m unittest discover -s tests -p test_golden_fixtures.py -v
```

Первая команда тестирования запускает Uvicorn на свободном локальном порту с подставной моделью.
Десять тестовых методов охватывают 36 запросов, включая сбои модели. Вторая команда проверяет
структуру контрольных входов и соответствие идентификаторов эталонным прогнозам.

Для ручной проверки с Ridge подготовьте [модель и метаданные](data/README.md) и запустите API:

```bash
uv run --locked uvicorn service.http_service:app --host 127.0.0.1 --port 8084
```

В другом терминале PowerShell отправьте запрос без обязательной нагрузки:

```powershell
curl.exe -i -H 'Content-Type: application/json' --data-raw '{"request_id":"z04-reject-001","observed_at":"2017-01-03T12:00:00"}' http://127.0.0.1:8084/predict
```

Ожидается HTTP 422 с указанием `zone_1_power`. Найдите в stdout запись с тем же
`request_id`. В ответе и журнале поле `prediction` отсутствует.

## Настройка среды разработки

Понадобятся Git и `uv`. Настройка проверена с `uv` 0.13.9. [Инструкция по установке uv для macOS, Linux и Windows](https://docs.astral.sh/uv/getting-started/installation/)

После клонирования выполните из корня репозитория:

```bash
uv sync --locked
uv run --locked pre-commit install
```

`uv sync --locked` создаёт окружение `.venv` и устанавливает зависимости, включая инструменты разработки, по версиям из [`uv.lock`](uv.lock). `uv` выбирает Python 3.14 по файлу [`.python-version`](.python-version) и при необходимости скачивает его. Команды `uv run` запускаются без ручной активации окружения.

`pre-commit install` подключает проверки перед коммитом. Эту команду выполняют один раз в каждом клоне.

## Запуск API в Docker

Команды для Bash или Zsh выполняются из корня проекта. Понадобится Docker с BuildKit.
После быстрой проверки выше образ `tetouan:v1` готов. Для ручного запуска используйте его
вместо `tetouan:local` в команде `docker run` ниже.

Для **отдельной проверки обучения** используйте другой клон. Следующие команды скачивают данные
и перезаписывают рабочие файлы в `artifacts/`. Копия в `golden/v1/` останется неизменной.

```bash
uv sync --locked
uv run --locked python -m data.prepare
uv run --locked python -m training.train
```

Сборка сверяет SHA-256 модели с метаданными и отдельно проверяет версии `uv.lock` обучения и сервиса. Для подтверждения именно исходной версии
v1 дополнительно выполните [проверку эталона](golden/README.md) командой
`uv run --locked python -m scripts.verify_golden`. При её ошибке используйте образ только для локальной диагностики.

```bash
docker build --build-arg VCS_REF="$(git rev-parse HEAD)" -t tetouan:local .
docker run -d --name tetouan-local --cpus=1 --memory=1g --read-only \
  -p 127.0.0.1:18000:8000 tetouan:local
```

Контейнер запускает один процесс Uvicorn без прав root. Модель и предобработка входят в образ.
Данные и GPU для запуска не нужны. Дождитесь готовности и отправьте первый контрольный запрос.

```bash
curl -fsS --retry 120 --retry-delay 1 --retry-all-errors --max-time 3 http://127.0.0.1:18000/ready
curl -fsS http://127.0.0.1:18000/health
head -n 1 golden/inputs.jsonl | curl -fsS -H 'Content-Type: application/json' \
  --data-binary @- http://127.0.0.1:18000/predict
docker logs tetouan-local
```

В ответе готовности ожидается `"model_loaded":true`. Сопоставьте ответ и запись журнала по
`request_id` со значением `golden-001`. Поле `code_version` относится к обучению модели.
Ревизия сборки сервиса хранится отдельно в метке образа. После проверки удалите контейнер.

```bash
docker image inspect tetouan:local --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}'
docker rm -f tetouan-local
```

## Проверка 20 прогнозов через HTTP

Для этой проверки нужны исходные артефакты v1 из [описания эталона](golden/README.md).
Из корня проекта соберите образ и запустите клиент. Если образ уже собран, достаточно последней команды.

```bash
uv run --locked python -m scripts.verify_golden
docker build --build-arg VCS_REF="$(git rev-parse HEAD)" -t tetouan:v1 .
uv run --locked python -m scripts.check_http_golden --image tetouan:v1
```

Клиент сверяет локальную модель, метаданные и файлы внутри образа, запускает отдельный контейнер
на свободном порту localhost с одним CPU и 1 ГиБ памяти и ждёт готовности до 120 секунд
(настраивается через `--startup-timeout`). Затем отправляет 20 запросов с тайм-аутом 5 секунд
и сверяет ответы по `request_id`. Проверяются HTTP 200, типы полей, три версии, `fallback_used=false`
и абсолютная разница прогноза не более `1e-6`. Клиент не обучает модель и не перезаписывает эталон.
После проверки он удаляет свой контейнер.

| Код выхода | Результат |
| --- | --- |
| 0 | Совпали все 20 ответов |
| 1 | Есть несовпадение или ошибка запроса. В выводе указаны ID и причины |
| 2 | Проверка не завершена. Проверьте комплект файлов, Docker и готовность сервиса |

Для тестирования самого клиента без Docker и модели выполните
`uv run --locked python -m unittest discover -s tests -p 'test_http_golden.py' -v`.

## Проверки кода

| Команда | Что проверяет |
| --- | --- |
| `uv run --locked ruff check .` | Ошибки и нарушения правил Ruff, например неиспользуемые импорты |
| `uv run --locked ruff format --check .` | Форматирование Python-кода |
| `uv run --locked ty check` | Согласованность типов в Python-коде |
| `uv run --locked pre-commit run --all-files` | Все проверки из [`.pre-commit-config.yaml`](.pre-commit-config.yaml) для файлов, известных Git |

Чтобы применить автоматические исправления Ruff, выполните:

```bash
uv run --locked ruff check --fix .
uv run --locked ruff format .
```

Если pre-commit изменил файлы, просмотрите изменения и повторно добавьте исправленные файлы в индекс. При обычном коммите pre-commit запускает проверки по файлам в индексе, а `ty` при запуске проверяет весь проект.
