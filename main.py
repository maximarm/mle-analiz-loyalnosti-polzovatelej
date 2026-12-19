from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

# Импорт класса из src
from src.processing import DataProcessor

# ------------------------------------------------------------------
# Инициализация окружения (load_dotenv() вызывается здесь)
# ------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

# Загружаем переменные из .env в os.environ
load_dotenv(dotenv_path=ENV_PATH)

DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")


def get_db_engine() -> create_engine:
    """Создаёт SQLAlchemy engine из переменных окружения."""
    missing = [
        name for name, value in [
            ("DB_USER", DB_USER),
            ("DB_PASSWORD", DB_PASSWORD),
            ("DB_HOST", DB_HOST),
            ("DB_PORT", DB_PORT),
            ("DB_NAME", DB_NAME),
        ] if not value
    ]
    if missing:
        raise RuntimeError(
            f"Не заданы переменные окружения: {', '.join(missing)}.\n"
            f"Проверь файл .env по пути {ENV_PATH} (образец — в .env.example)."
        )

    connection_string = (
        f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )
    return create_engine(connection_string)


SQL_QUERY = '''
SELECT 
    p.user_id,
    p.device_type_canonical,
    p.order_id,
    p.created_dt_msk,
    p.created_ts_msk,
    p.currency_code,
    p.revenue,
    p.tickets_count,
    p.created_dt_msk::date - LAG(created_dt_msk::date) OVER (
        PARTITION BY user_id 
        ORDER BY created_dt_msk::date
    ) AS days_since_prev,
    p.event_id,
    e.event_name_code as event_name,
    e.event_type_main,
    p.service_name,
    r.region_name,
    c.city_name
FROM afisha.purchases AS p
JOIN afisha.events AS e ON p.event_id = e.event_id
JOIN afisha.city AS c ON e.city_id = c.city_id
JOIN afisha.regions AS r ON c.region_id = r.region_id
WHERE device_type_canonical IN ('mobile', 'desktop') 
  AND e.event_type_main != 'фильм'
ORDER BY p.user_id ASC;
'''


def load_or_fetch_events(cache_path: Path) -> Path:
    """
    Если CSV-кэш есть — возвращает путь к нему.
    Если нет — подключается к БД, выгружает данные, сохраняет в CSV и возвращает путь.
    """
    if cache_path.exists():
        print(f"   Данные найдены в кэше: {cache_path}")
        return cache_path

    print("   CSV не найден, выгружаю данные из БД...")
    engine = get_db_engine()
    df = pd.read_sql_query(SQL_QUERY, con=engine)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"   Выгружено строк: {len(df)}, сохранено в {cache_path}")
    return cache_path


# ------------------------------------------------------------------
# Основной пайплайн
# ------------------------------------------------------------------

def main() -> None:
    # Папка data лежит рядом с main.py в корне
    events_path = BASE_DIR / "data" / "raw_events.csv"

    processor = DataProcessor(revenue_quantile=0.99)

    # Логика загрузки: CSV или БД
    if events_path.exists():
        print("1. Загрузка данных из CSV...")
        processor.load_events(events_path)
    else:
        print("1. Подключение к БД и выгрузка данных...")
        events_path = load_or_fetch_events(events_path)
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










# from pathlib import Path

# from src.processing import DataProcessor


# BASE_DIR = Path(__file__).resolve().parent


# def main() -> None:
#     events_path = BASE_DIR / "data" / "raw_events.csv"

#     print("1. Загрузка данных...")
#     processor = DataProcessor(revenue_quantile=0.99)
#     processor.load_events(events_path)
#     print(f"   Загружено строк: {len(processor.events)}")

#     print("2. Предобработка данных...")
#     processor.preprocess()
#     print(f"   Удалено дубликатов: {processor.duplicates_removed}")

#     print("3. Построение профилей пользователей...")
#     processor.build_profiles()

#     print("4. Фильтрация аномальных профилей...")
#     processor.filter_profiles()

#     print("\n" + processor.build_report())


# if __name__ == "__main__":
#     main()



