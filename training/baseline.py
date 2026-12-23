"""Наивный прогноз нагрузки по последнему измерению."""

import pandas as pd


def predict_last_observation(inputs: pd.DataFrame) -> pd.Series:
    """Вернуть последнее известное измерение для каждого запроса."""
    return inputs["zone_1_power"]
