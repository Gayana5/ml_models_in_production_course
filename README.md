# Прогноз потребления электроэнергии в Тетуане

Командный проект по курсу «Запуск ML моделей в промышленной среде», тема № 9. [Описание датасета UCI](https://archive.ics.uci.edu/dataset/849/power%2Bconsumption%2Bof%2Btetouan%2Bcity)
Модель прогнозирует потребление электроэнергии в зоне № 1 Тетуана на 10 минут вперёд по времени и значению последнего измерения.

## Быстрая проверка v1 из чистого клона

Для проверки нужны Git, uv, Docker с BuildKit и Bash или Zsh. При первом запуске нужен доступ к сети.
Клонируйте интеграционную ветку. Если опубликован сдаваемый тег `z5`, укажите его в `--branch`.
Если у вас уже есть чистый клон нужной версии, начните со второго блока в корне репозитория.

```bash
git clone --branch feature/docker-golden https://github.com/Gayana5/ml_models_in_production_course.git tetouan-ml &&
  cd tetouan-ml
```

Набор данных и повторное обучение для проверки API не нужны.

```bash
uv sync --locked &&
  mkdir -p artifacts &&
  { test -e artifacts/model.joblib || cp golden/v1/model.joblib artifacts/; } &&
  { test -e artifacts/build-info.json || cp golden/v1/build-info.json artifacts/; } &&
  uv run --locked python -m scripts.verify_golden &&
  docker build --build-arg VCS_REF="$(git rev-parse HEAD)" -t tetouan:v1 . &&
  uv run --locked python -m scripts.check_http_golden --image tetouan:v1
```

Ожидается `Совпало 20/20` и код выхода 0. [Фактический прогон и журнал](experiments/reports/docker-golden.md).
Блок копирует только отсутствующие файлы. Если в `artifacts/` уже другая модель, откройте
чистый клон или отдельное рабочее дерево. Загружайте joblib только из доверенной копии проекта.

## Документация проекта

- [Подготовка данных, обучение и проверка воспроизводимости](data/README.md)
- [Постановка задачи и признаки модели](docs/model-inputs.md)
- [Запуск HTTP-сервиса и контракт API](docs/http-contract.md)
- [Проверки Z04 и примеры журналов](docs/z04-http-tests.md)
- [План и результаты измерений Z05](docs/z05-load-test.md)
- [Решение о выпуске v1](docs/release-decision.md)

## Запуск API в Docker

Сначала пройдите быструю проверку выше. Единственный [Dockerfile](Dockerfile) копирует
[исходную модель Z03](golden/v1/) и метаданные из Git. Временные результаты обучения из
`artifacts/` в образ не попадают. Клиент сверяет рабочие файлы с манифестом и с содержимым образа.
Для всех проверок ниже используйте один и тот же образ и свободный порт 8084.

```bash
docker run -d --name tetouan-z05 --cpus=1 --memory=1g --read-only \
  -p 127.0.0.1:8084:8000 tetouan:v1
docker inspect --format '{{.Image}} {{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}' tetouan-z05
docker exec tetouan-z05 sha256sum artifacts/model.joblib uv.lock service/http_service.py
uv run --locked python -m scripts.load_test --port 8084 --check-only
curl -fsS http://127.0.0.1:8084/ready
head -n 1 golden/inputs.jsonl | curl -fsS -H 'Content-Type: application/json' \
  --data-binary @- http://127.0.0.1:8084/predict
docker logs --tail 10 tetouan-z05
```

Команда `--check-only` ждёт готовности до 120 секунд и проверяет 20 ответов до начала измерений.
В журнале и ответе найдите `golden-001`. Поле `code_version` указывает на код обучения.
Коммит сборки сервиса записан в метке образа `org.opencontainers.image.revision`.

## Проверка входа и отказов Z04

Следующая команда запускает все тесты, включая проверку неизменности прогноза при смене
`request_id` на работающем сервисе. Ещё 36 сценариев выполняются через локальный Uvicorn
с управляемой моделью. Для повторения этих сценариев внутри контейнера передайте тест через stdin.

```bash
SERVICE_URL=http://127.0.0.1:8084 uv run --locked python -m unittest discover -s tests -v
(cat tests/test_z04_http.py; printf '\nimport unittest\nunittest.main(verbosity=2)\n') | \
  docker exec -i tetouan-z05 /app/.venv/bin/python -B -
```

Проверить отказ на исходной модели можно запросом без нагрузки. Ожидается HTTP 422,
причина в `detail` и та же запись в журнале по `request_id`. Прогноз должен отсутствовать.

```bash
curl -i -H 'Content-Type: application/json' \
  -d '{"request_id":"z04-reject-001","observed_at":"2017-01-03T12:00:00"}' \
  http://127.0.0.1:8084/predict
docker logs --tail 5 tetouan-z05
```

## Нагрузочный эксперимент Z05

Оставьте тот же контейнер запущенным. Во время замеров не отправляйте другие запросы.
Полный прогон занимает около четырёх минут. Отчёт нового запуска записывается отдельно
от [зафиксированных результатов](experiments/reports/z05-docker.json).

```bash
uv run --locked python -m scripts.load_test --port 8084 --output experiments/reports/z05-run.json
```

Код 0 подтверждает бюджет на 20 RPS. При коде 1 проверьте сообщения клиента и статус
целевого уровня в JSON. После проверки остановите и удалите тестовый контейнер.

```bash
docker rm -f tetouan-z05
```

## Независимое обучение и приёмка Z03

Для [повторного обучения](data/README.md) используйте отдельное рабочее дерево.
Команда `training.train` заменяет рабочую модель в `artifacts/`. Чтобы повторить
[приёмку исходной модели](experiments/reports/z03-holdout.md), в клоне с проверенной
v1 выполните следующие команды без повторного обучения.

```bash
uv run --locked python -m data.prepare
uv run --locked python -m training.accept_z03
```

Ожидаемый код приёмки — 1. На буднях снижение MAE составило 0,948 % при пороге 1 %.
Код 2 означает, что подтвердить приёмку не удалось.

## Настройка среды разработки

Понадобятся Git и `uv`. Настройка проверена с `uv` 0.13.9. [Инструкция по установке uv для macOS, Linux и Windows](https://docs.astral.sh/uv/getting-started/installation/)

После клонирования выполните из корня репозитория:

```bash
uv sync --locked
uv run --locked pre-commit install
```

`uv sync --locked` создаёт окружение `.venv` и устанавливает зависимости, включая инструменты разработки, по версиям из [`uv.lock`](uv.lock). `uv` выбирает Python 3.14 по файлу [`.python-version`](.python-version) и при необходимости скачивает его. Команды `uv run` запускаются без ручной активации окружения.

`pre-commit install` подключает проверки перед коммитом. Эту команду выполняют один раз в каждом клоне.

## Проверка 20 прогнозов через HTTP

Сборка и запуск описаны в [быстрой проверке](#быстрая-проверка-v1-из-чистого-клона).
Для повтора на уже собранном образе выполните `uv run --locked python -m scripts.check_http_golden --image tetouan:v1`.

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
