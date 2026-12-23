"""Подготовка данных Тетуана. Запуск из корня: python -m data.prepare."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/849/data.csv"
RAW_CSV = Path(__file__).resolve().parent / "raw" / "tetouan.csv"
EXPECTED_SHA256 = "ca8b2f30cf07dd872cb7f2aa45dac110ee38dbe5fc5910a6ff4bcc530dae3a40"

# Ближайшие начала недель к границам 60% и 80% исходного ряда.
HOLDOUT_START = pd.Timestamp("2017-08-07")
RESERVE_START = pd.Timestamp("2017-10-16")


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


def split_by_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    timestamps = df["DateTime"]
    train = df.loc[timestamps < HOLDOUT_START]
    holdout = df.loc[(timestamps >= HOLDOUT_START) & (timestamps < RESERVE_START)]
    reserve = df.loc[timestamps >= RESERVE_START]
    return train, holdout, reserve


def build_pairs(part: pd.DataFrame) -> pd.DataFrame:
    observed_at = part["DateTime"]
    power = part["Zone 1 Power Consumption"]

    pairs = pd.DataFrame(
        {
            "observed_at": observed_at,
            "zone_1_power": power,
            "target_at": observed_at.shift(-1),  # -1 moves up, so we'll have next value
            "target_zone_1_power": power.shift(-1),
        }
    )
    return pairs.iloc[:-1]  # -1 excludes line from next period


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

    train, holdout, reserve = split_by_time(df)
    assert (len(train), len(holdout), len(reserve)) == (31_392, 10_080, 10_944)

    train_pairs = build_pairs(train)
    holdout_pairs = build_pairs(holdout)
    reserve_pairs = build_pairs(reserve)

    assert (len(train_pairs), len(holdout_pairs), len(reserve_pairs)) == (
        len(train) - 1,
        len(holdout) - 1,
        len(reserve) - 1,
    )

    processed_dir = Path(__file__).resolve().parent / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    splits = {}
    for name, part, pairs in (
        ("train", train, train_pairs),
        ("holdout", holdout, holdout_pairs),
        ("reserve", reserve, reserve_pairs),
    ):
        pairs.to_csv(
            processed_dir / f"{name}.csv",
            index=False,
            date_format="%Y-%m-%dT%H:%M:%S",
        )
        splits[name] = {
            "file": f"{name}.csv",
            "first_source_at": part["DateTime"].iloc[0].isoformat(),
            "last_source_at": part["DateTime"].iloc[-1].isoformat(),
            "source_rows": len(part),
            "pairs": len(pairs),
        }

    hours = reserve_pairs["observed_at"].dt.hour
    evening_count = int(((hours >= 18) & (hours < 22)).sum())
    other_count = len(reserve_pairs) - evening_count
    evening_share = evening_count / len(reserve_pairs)

    batch_size = 300
    normal_evening = round(batch_size * evening_share)
    shifted_evening = round(batch_size * evening_share * 1.5)

    needed_evening = 2 * normal_evening + shifted_evening
    needed_other = 3 * batch_size - needed_evening

    if evening_count < needed_evening or other_count < needed_other:
        raise ValueError("Not enough pairs is reserve")

    manifest = {
        "data_version": "d1",
        "dataset": "Power Consumption of Tetouan City",
        "authors": ["Abdulwahed Salam", "Abdelaaziz El Hibaoui"],
        "doi": "10.24432/C5B034",
        "license": "CC BY 4.0",
        "source_url": DATA_URL,
        "source_sha256": EXPECTED_SHA256,
        "horizon_minutes": 10,
        "splits": splits,
        "reserve_segment": {
            "field": "observed_at",
            "start_inclusive": "18:00",
            "end_exclusive": "22:00",
            "evening_pairs": evening_count,
            "other_pairs": other_count,
            "evening_share": evening_share,
            "batch_size": batch_size,
            "evening_per_batch": [normal_evening, normal_evening, shifted_evening],
        },
    }

    manifest_path = processed_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
