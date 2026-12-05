"""Подготовка данных Тетуана. Запуск из корня: python -m data.prepare."""


def get_data():
    from ucimlrepo import fetch_ucirepo

    # fetch dataset
    power_consumption_of_tetouan_city = fetch_ucirepo(id=849)

    # metadata
    print(power_consumption_of_tetouan_city.metadata)

    # variable information
    print(power_consumption_of_tetouan_city.variables)

    return power_consumption_of_tetouan_city


def main() -> None:
    # Постановка, доступность полей и пример запроса описаны в docs/model-inputs.md.

    # data (as pandas dataframes)
    df = get_data()
    X = df.data.features
    y = df.data.targets

    print(X.head())
    print(y.head())

    # TODO(04): @krevetka-is-afk Добавь data/raw/, data/processed/ и artifacts/ в .gitignore.

    # TODO(05): @krevetka-is-afk Сохрани CSV с https://archive.ics.uci.edu/static/public/849/data.csv
    # в data/raw/tetouan.csv. Текущий вызов ucimlrepo можно использовать для разведки.

    # TODO(06): @krevetka-is-afk Сверь SHA-256 скачанного файла до разбора таблицы.
    # Ожидается ca8b2f30cf07dd872cb7f2aa45dac110ee38dbe5fc5910a6ff4bcc530dae3a40.
    # При несовпадении останови подготовку выборок.

    # TODO(07): @krevetka-is-afk Прочитай проверенный CSV через pandas. В исходной таблице
    # ожидаются 52 416 строк и все девять столбцов.

    # TODO(08): @krevetka-is-afk Разбери DateTime и отсортируй таблицу по времени.
    # Проверь уникальность отметок и шаг ровно 10 минут.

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
