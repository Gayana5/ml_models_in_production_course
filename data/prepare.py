"""Подготовка данных Тетуана. Запуск из корня: python -m data.prepare."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/849/data.csv"
RAW_CSV = Path(__file__).resolve().parent / "raw" / "tetouan.csv"
EXPECTED_SHA256 = "ca8b2f30cf07dd872cb7f2aa45dac110ee38dbe5fc5910a6ff4bcc530dae3a40"


def get_data():
    exists = RAW_CSV.is_file()
    raw = None
    if exists:
        raw = RAW_CSV.read_bytes()
    else:
        with urlopen(DATA_URL, timeout=30) as response:
            raw = response.read()

    if sha256(raw).hexdigest() != EXPECTED_SHA256:
        raise ValueError(f"sha256 does not match: {RAW_CSV}")

    if not exists:
        RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=RAW_CSV.parent) as temp_dir:
            temp_csv = Path(temp_dir) / RAW_CSV.name
            temp_csv.write_bytes(raw)
            temp_csv.replace(RAW_CSV)

    return RAW_CSV


def main() -> None:
    # data (as pandas dataframes)
    df = pd.read_csv(get_data())

    assert df.shape == (52416, 9)

    df["DateTime"] = pd.to_datetime(df["DateTime"], format="%m/%d/%Y %H:%M")
    df = df.sort_values("DateTime").reset_index(drop=True)

    if not df["DateTime"].is_unique:
        raise ValueError("In DateTime non uniq timestamps")

    intervals = df["DateTime"].diff().iloc[1:]
    if not intervals.eq(pd.Timedelta(minutes=10)).all():
        raise ValueError("There must be 10 minutes intervals in sequence")

    date_range = (df["DateTime"].iloc[0], df["DateTime"].iloc[-1])
    expected_range = (pd.Timestamp("2017-01-01"), pd.Timestamp("2017-12-30 23:50"))
    if date_range != expected_range:
        raise ValueError(f"Unexpected source date range: {date_range}")

    # TODO(09): @krevetka-is-afk Раздели исходные строки по времени на train, holdout и reserve.
    # Ожидаемые размеры — 31 449 / 10 483 / 10 484 строк.

    # TODO(10): @krevetka-is-afk Построй пары внутри каждой части. Для строки с наблюдениями
    # в t сохрани target_at и нагрузку зоны № 1 в t + 10 минут как цель.
    # Строку без следующего измерения в этой части исключи.

    # TODO(11): @krevetka-is-afk Запиши train.csv, holdout.csv и reserve.csv в data/processed/.
    # Проверь итоговые размеры — 31 448 / 10 482 / 10 483 пар.

    # TODO(12): @krevetka-is-afk Подсчитай пары в резерве с 18:00 включительно до 22:00.
    # Проверь запас для трёх непересекающихся пакетов по 300, включая один
    # со сдвигом доли вечерних запросов примерно в 1,5 раза.

    # TODO(13): @krevetka-is-afk Сохрани data/processed/manifest.json с источником, авторами,
    # DOI 10.24432/C5B034, лицензией CC BY 4.0, SHA-256 CSV, версией данных,
    # границами частей, размерами выборок и подсчётом по резерву.

    raise NotImplementedError("Выполни TODO в data/prepare.py")


if __name__ == "__main__":
    main()
