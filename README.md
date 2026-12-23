# Прогноз потребления электроэнергии в Тетуане

Командный проект по курсу «Запуск ML моделей в промышленной среде», тема № 9. [Описание датасета UCI](https://archive.ics.uci.edu/dataset/849/power%2Bconsumption%2Bof%2Btetouan%2Bcity)
Модель прогнозирует потребление электроэнергии в зоне № 1 Тетуана на 10 минут вперёд по времени и значению последнего измерения.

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
