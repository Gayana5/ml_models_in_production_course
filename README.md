# Прогноз потребления электроэнергии в Тетуане

Командный проект по курсу «Запуск ML моделей в промышленной среде». Тема № 9 – прогноз нагрузки городской зоны по данным Тетуана. [Описание датасета UCI](https://archive.ics.uci.edu/dataset/849/power%2Bconsumption%2Bof%2Btetouan%2Bcity)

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

## HTTP-сервис Z02

[Контракт, формат модели и пример запуска](docs/http-contract.md)
