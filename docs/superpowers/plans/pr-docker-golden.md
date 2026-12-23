# Z02–Z05. Единая сборка Ridge v1 и проверка HTTP-сервиса

Включены доработки API, тесты Z03 и Z04 и генератор нагрузки из `feature/z05-http-load` (`de9baad`).
Сохранены авторство и история изменений команды. В корне остался один Dockerfile.
Он берёт оригинальную модель Z03 из `golden/v1/` и проверяет её по манифесту.
Заново обученная локальная модель в образ не попадает. HTTP-тест и генератор нагрузки
используют общую проверку эталонных ответов и версий.

## Как повторить

В чистом клоне ветки PR из корня проекта выполните в Bash или Zsh

```bash
(
set -e
uv sync --locked
mkdir -p artifacts
cp -n golden/v1/model.joblib golden/v1/build-info.json artifacts/
uv run --locked python -m scripts.verify_golden
docker build --build-arg VCS_REF="$(git rev-parse HEAD)" -t tetouan:v1 .
uv run --locked python -m scripts.check_http_golden --image tetouan:v1
docker run -d --name tetouan-z05 --cpus=1 --memory=1g --read-only -p 127.0.0.1:8084:8000 tetouan:v1
trap 'docker rm -f tetouan-z05' EXIT
uv run --locked python -m scripts.load_test --port 8084 --check-only
SERVICE_URL=http://127.0.0.1:8084 uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m scripts.load_test --port 8084 --output experiments/reports/z05-run.json
)
```

## Результаты

В чистом клоне прошли 36 тестов. Внутри контейнера отдельно прошли 10 тестов HTTP-контракта.

- [Сборка и эталон](../../../experiments/reports/docker-golden.md) — 20/20, максимальная ошибка 0.
- [Контракт](../../z04-http-tests.md) — 36 сценариев с управляемой моделью и 9 проверок реального Ridge с журналом.
- [Нагрузка](../../z05-load-test.md) — подтверждены 20 RPS, p95 33,22 мс, 0 ошибок из 1 200.
- 40 RPS не подтверждены. В первой серии пропущено одно окно, в [повторной](../../../experiments/reports/z05-repeat-40.json) — пять окон и 144 тайм-аута.
- [Решение о выпуске](../../release-decision.md) — отложить. На буднях снижение MAE 0,948 % при пороге 1 %. Критерии Z03 не менялись.

Проверенный код сборки — `4300dbc`. Следующие изменения касаются документации и результатов.
Слияние PR и постановка контрольного тега `z5` остаются за командой.
