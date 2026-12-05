"""Фиксация контрольных прогнозов. Запуск: python -m training.freeze_golden."""


def main() -> None:
    # TODO(27): @krevetka-is-afk Подготовь с автором HTTP-теста golden/inputs.jsonl с 20 или более
    # допустимыми запросами с уникальными request_id. Используй обучающую часть
    # или составь синтетические входы по контракту. Покрой будни, выходные,
    # переход через полночь и разные уровни нагрузки.

    # TODO(28): @krevetka-is-afk Сверь SHA-256 артефакта с build-info.json перед загрузкой.

    # TODO(29): @krevetka-is-afk Посчитай прогнозы из сохранённого Pipeline до HTTP-прогона.
    # Запиши request_id и prediction в golden/expected.jsonl отдельной командой.

    # TODO(30): @krevetka-is-afk Передай автору HTTP-теста оба файла, версию и SHA-256 модели.
    # Заранее согласуйте числовой допуск с учётом округления в API.

    raise NotImplementedError("Выполни TODO в training/freeze_golden.py")


if __name__ == "__main__":
    main()
