"""Преобразования входов модели, используемые при обучении и прогнозировании."""

import pandas as pd


def build_features(inputs: pd.DataFrame) -> pd.DataFrame:
    observed_at = pd.to_datetime(inputs["observed_at"], format="%Y-%m-%dT%H:%M:%S")

    return pd.DataFrame(
        {
            "minute_of_day": observed_at.dt.hour * 60 + observed_at.dt.minute,
            "day_of_week": observed_at.dt.day_of_week,
            "zone_1_power": pd.to_numeric(inputs["zone_1_power"]),
        }
    )
