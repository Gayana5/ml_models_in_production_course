"""Обучение модели v1. Запуск из корня: python -m training.train."""


def main() -> None:
    # TODO(16): @krevetka-is-afk Загрузи манифест и train.csv. Выдели цель отдельно от входных полей.
    # Данные holdout и reserve остаются за пределами скрипта обучения.

    # TODO(17): @krevetka-is-afk Выдели последний по времени отрезок train.csv для валидации.
    # Убери из раннего отрезка пару, если её target_at попадает в поздний.

    # TODO(18): @krevetka-is-afk Посчитай MAE наивного прогноза на позднем отрезке train.csv.
    # Наивный прогноз — последнее измерение нагрузки зоны № 1.

    # TODO(19): @krevetka-is-afk Собери Pipeline с Ridge, явным alpha и преобразованием из
    # training.features. Обучи его на раннем отрезке и посчитай MAE на позднем.

    # TODO(20): @krevetka-is-afk Если доступность погоды подтверждена в TODO(02), сравни вариант
    # с температурой в t с вариантом без неё. Используй те же временные отрезки
    # и MAE. Зафиксируй результат сравнения и выбранный состав входов.

    # TODO(21): @krevetka-is-afk Сверь окончательные поля запроса и смысл идентификаторов версий
    # с автором API. Передай автору Dockerfile путь к модулю преобразователя.

    # TODO(22): @krevetka-is-afk Обучи выбранный Pipeline на всём train.csv.

    # TODO(23): @krevetka-is-afk Сохрани обученный Pipeline в artifacts/model.joblib.

    # TODO(24): @krevetka-is-afk Сохрани artifacts/build-info.json с model_version, code_version,
    # data_version, SHA-256 модели и uv.lock, версиями Python и библиотек,
    # параметрами и размером обучающей выборки.

    # TODO(25): @krevetka-is-afk Загрузи сохранённый Pipeline и сравни его прогноз с прогнозом
    # до сохранения на одинаковом допустимом входе.

    # TODO(26): @krevetka-is-afk Запиши команды подготовки данных и обучения для коллег.
    # Укажи, как проверить эквивалентность повторного обучения.

    raise NotImplementedError("Выполни TODO в training/train.py")


if __name__ == "__main__":
    main()
