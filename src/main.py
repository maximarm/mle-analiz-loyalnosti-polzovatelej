from pathlib import Path

from processing import DataProcessor


BASE_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    events_path = BASE_DIR / "data" / "raw_events.csv"

    print("1. Загрузка данных...")
    processor = DataProcessor(revenue_quantile=0.99)
    processor.load_events(events_path)
    print(f"   Загружено строк: {len(processor.events)}")

    print("2. Предобработка данных...")
    processor.preprocess()
    print(f"   Удалено дубликатов: {processor.duplicates_removed}")

    print("3. Построение профилей пользователей...")
    processor.build_profiles()

    print("4. Фильтрация аномальных профилей...")
    processor.filter_profiles()

    print("\n" + processor.build_report())


if __name__ == "__main__":
    main()
