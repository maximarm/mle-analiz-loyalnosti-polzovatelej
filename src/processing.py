from __future__ import annotations  # строго первая строка

import numpy as np
import pandas as pd
import phik
from pathlib import Path
from typing import Optional, Sequence

CURRENCY_URL = "https://code.s3.yandex.net/datasets/final_tickets_tenge_df.csv"

# Поля для поиска неявных дубликатов: с учётом устройства и оператора (замечание ревьюера)
DUPLICATE_SUBSET: Sequence[str] = (
    "user_id",
    "event_id",
    "revenue_rub",
    "tickets_count",
    "created_ts_msk",
    "device_type_canonical",
    "service_name",
)

CAT_COLS: Sequence[str] = ("service_name", "region_name", "city_name")


class DataProcessor:
    """Загрузка, предобработка и анализ данных о заказах Яндекс Афиши."""

    def __init__(self, revenue_quantile: float = 0.99) -> None:
        self.revenue_quantile = revenue_quantile
        self.events: Optional[pd.DataFrame] = None
        self.profiles: Optional[pd.DataFrame] = None

        # метрики предобработки — для отчёта
        self.duplicates_removed: int = 0
        self.revenue_filtered_share: float = 0.0
        self.profiles_removed_share: float = 0.0

    # ------------------------------------------------------------------
    # Задача 3.1: загрузка данных
    # ------------------------------------------------------------------

    def load_events(self, path: str | Path) -> pd.DataFrame:
        """Загружает CSV с заказами, ранее выгруженный из БД через SQL."""
        self.events = pd.read_csv(path)
        return self.events

    def load_currency(self, path: str | Path | None = None) -> pd.DataFrame:
        """Загружает курсы валют (KZT -> RUB): локально или по ссылке из первой части."""
        source: str | Path = path if path is not None else CURRENCY_URL
        currency = pd.read_csv(source)
        currency["data"] = currency["data"].astype("datetime64[ns]")
        return currency

    # ------------------------------------------------------------------
    # Задача 3.1: предобработка
    # ------------------------------------------------------------------

    def preprocess(self, events: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Приводит типы, конвертирует валюту и чистит данные.

        1. типы дат и компактные числовые типы;
        2. нормализация номинальных признаков;
        3. конвертация выручки KZT -> RUB по курсу на дату заказа;
        4. удаление неявных дубликатов (с устройством и оператором);
        5. сортировка по полной отметке времени created_ts_msk;
        6. фильтрация верхней 1% выручки по 99-му перцентилю.
        """
        if events is not None:
            self.events = events
        if self.events is None:
            raise ValueError("Сначала вызовите load_events().")

        df = self.events.copy()

        # --- типы ---
        df["created_dt_msk"] = df["created_dt_msk"].astype("datetime64[s]")
        df["created_ts_msk"] = df["created_ts_msk"].astype("datetime64[s]")
        for col in df.select_dtypes(include="float64"):
            df[col] = pd.to_numeric(df[col], downcast="float")
        for col in df.select_dtypes(include="int64"):
            df[col] = pd.to_numeric(df[col], downcast="integer")

        # --- нормализация категорий ---
        for col in CAT_COLS:
            df[col] = df[col].str.lower().str.strip().str.replace(" ", "_")

        # --- конвертация валюты (до фильтрации выручки) ---
        currency = self.load_currency()
        df = df.merge(
            currency[["data", "curs", "nominal"]],
            left_on="created_dt_msk", right_on="data", how="left",
        )
        df["revenue_rub"] = np.where(
            df["currency_code"] == "kzt",
            df["curs"] * df["revenue"] / df["nominal"],
            df["revenue"],
        )
        df = df.drop(columns=["data", "curs", "nominal"])

        # --- неявные дубликаты ---
        before = df.shape[0]
        df = df.drop_duplicates(subset=DUPLICATE_SUBSET)
        self.duplicates_removed = before - df.shape[0]

        # --- сортировка по полной отметке времени (для корректного .first()) ---
        df = df.sort_values(["user_id", "created_ts_msk"]).reset_index(drop=True)

        # --- фильтрация выбросов выручки ---
        upper = df["revenue_rub"].quantile(self.revenue_quantile)
        self.revenue_filtered_share = float((df["revenue_rub"] > upper).mean())
        df = df[df["revenue_rub"] <= upper]

        self.events = df
        return df

    # ------------------------------------------------------------------
    # Задача 3.2: профиль пользователя
    # ------------------------------------------------------------------

    def build_profiles(self, events: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Строит профиль пользователя: даты заказов, признаки первого заказа,
        число заказов, средняя выручка, средний интервал, is_two, день недели."""
        if events is not None:
            self.events = events
        if self.events is None:
            raise ValueError("Сначала вызовите preprocess().")

        df = self.events

        agg = df.groupby("user_id", as_index=False).agg(
            first_order=("created_dt_msk", "min"),
            last_order=("created_dt_msk", "max"),
            orders_count=("order_id", "count"),
            avg_revenue_rub=("revenue_rub", "mean"),
        )

        first_orders = df.groupby("user_id").agg(
            device_type_canonical=("device_type_canonical", "first"),
            region_name=("region_name", "first"),
            event_type_main=("event_type_main", "first"),
        ).reset_index()

        gaps = df.groupby("user_id")["created_dt_msk"].diff()
        avg_gap = gaps.groupby(df["user_id"]).mean().dt.days.reset_index()
        avg_gap.columns = ["user_id", "avg_time_between_orders"]

        profiles = agg.merge(first_orders, on="user_id").merge(avg_gap, on="user_id")
        profiles["is_two"] = (profiles["orders_count"] >= 2).astype("int")
        profiles["day_of_week"] = profiles["first_order"].dt.strftime("%a")

        self.profiles = profiles
        return profiles

    def filter_profiles(self, profiles: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Удаляет аномальные профили: отрицательная средняя выручка
        (возвраты превысили покупки) и верхний 1% по числу заказов."""
        if profiles is not None:
            self.profiles = profiles
        if self.profiles is None:
            raise ValueError("Сначала вызовите build_profiles().")

        total = len(self.profiles)
        neg_mask = self.profiles["avg_revenue_rub"] < 0
        self.negative_profiles_removed = int(neg_mask.sum())

        upper = self.profiles["orders_count"].quantile(self.revenue_quantile)
        filtered = self.profiles[
            (~neg_mask) & (self.profiles["orders_count"] <= upper)
        ].copy()

        self.profiles_removed_share = (total - len(filtered)) / total
        self.profiles = filtered
        return filtered

    # ------------------------------------------------------------------
    # Задача 3.2: Retention по сегментам и гипотезы
    # ------------------------------------------------------------------

    def retention_by_segments(
        self,
        columns: Sequence[str] = ("event_type_main", "device_type_canonical", "region_name"),
        top_n: int = 10,
    ) -> dict[str, pd.DataFrame]:
        """Доля пользователей с 2+ заказами по каждому сегменту.

        Для длинных списков (регионы) оставляет top_n по размеру сегмента.
        """
        if self.profiles is None:
            raise ValueError("Сначала вызовите build_profiles().")

        result: dict[str, pd.DataFrame] = {}
        for col in columns:
            data = (
                self.profiles.groupby(col)
                .agg(users=("user_id", "count"), repeat=("is_two", "sum"))
                .reset_index()
            )
            data["retention"] = data["repeat"] / data["users"]
            if data[col].nunique() > top_n:
                data = data.nlargest(top_n, "users")
            result[col] = data.sort_values("retention", ascending=False)
        return result

    def check_hypotheses(self) -> dict[str, str]:
        """Проверяет продуктовые гипотезы, описывая различия без причинных утверждений."""
        if self.profiles is None:
            raise ValueError("Сначала вызовите build_profiles().")

        overall = self.profiles["is_two"].mean()
        conclusions: dict[str, str] = {}

        # Гипотеза 1: тип мероприятия и возврат
        by_event = self.profiles.groupby("event_type_main")["is_two"].agg(["mean", "count"])
        spread = by_event["mean"].max() - by_event["mean"].min()
        conclusions["Гипотеза 1 (тип мероприятия)"] = (
            f"Средний retention по выборке: {overall:.1%}. "
            f"Диапазон по типам мероприятий: от {by_event['mean'].min():.1%} "
            f"({by_event['mean'].idxmin()}) до {by_event['mean'].max():.1%} "
            f"({by_event['mean'].idxmax()}); разброс {spread:.1%}. "
            + ("Различия малы — тип мероприятия слабо дифференцирует возврат."
               if spread < 0.10 else
               "Различия заметны — стоит изучить сегменты глубже.")
        )

        # Гипотеза 2: размер региона и возврат
        by_region = self.profiles.groupby("region_name")["is_two"].agg(["mean", "count"])
        corr = by_region["mean"].corr(by_region["count"], method="spearman")
        conclusions["Гипотеза 2 (размер региона)"] = (
            f"Корреляция Спирмена между числом пользователей региона и retention: {corr:.2f}. "
            + ("Связи не обнаружено — крупность региона не определяет возврат."
               if abs(corr) < 0.3 else
               "Связь присутствует, но требует осторожной интерпретации.")
        )
        return conclusions

    # ------------------------------------------------------------------
    # Задача 3.2: корреляционный анализ
    # ------------------------------------------------------------------

    def correlation_analysis(self, use_segments: bool = True) -> pd.Series:
        """Матрица phi_k по признакам профиля; возвращается столбец для числа заказов.

        При use_segments=True числовое поле orders_count заменяется категориальным
        сегментом (1, 2, 3–4, 5+ заказов), чтобы снять вырожденность распределения.
        """
        if self.profiles is None:
            raise ValueError("Сначала вызовите build_profiles().")

        df = self.profiles.copy()
        interval_cols = ["avg_revenue_rub", "avg_time_between_orders"]

        if use_segments:
            df["orders_segment"] = pd.cut(
                df["orders_count"],
                bins=[0, 1, 2, 4, np.inf],
                labels=["1 заказ", "2 заказа", "3-4 заказа", "5+ заказов"],
            )
            target_col = "orders_segment"
        else:
            target_col = "orders_count"
            interval_cols.append("orders_count")

        features = [
            "device_type_canonical",
            "region_name",
            "event_type_main",
            target_col,
            "avg_revenue_rub",
            "avg_time_between_orders",
            "is_two",
            "day_of_week",
        ]

        matrix = phik.phik_matrix(df[features], interval_cols=interval_cols)
        self.phik_matrix = matrix
        return matrix[target_col].sort_values(ascending=False)

    # ------------------------------------------------------------------
    # Итоговый отчёт (аналог шага 5 из ноутбука)
    # ------------------------------------------------------------------

    def build_report(self) -> str:
        """Формирует краткий итоговый отчёт по всем ключевым результатам."""
        if self.profiles is None:
            raise ValueError("Сначала вызовите build_profiles().")

        profiles = self.profiles
        corr = self.correlation_analysis()
        top_corr = corr.drop(target := corr.index[0]).head(3)
        hypotheses = self.check_hypotheses()

        lines = [
            "=" * 60,
            "ИТОГОВЫЙ ОТЧЁТ: лояльность пользователей Яндекс Афиши",
            "=" * 60,
            "",
            "--- Предобработка ---",
            f"Удалено неявных дубликатов заказов: {self.duplicates_removed}",
            f"Отфильтровано строк по выручке (>{self.revenue_quantile:.0%} перцентиль): "
            f"{self.revenue_filtered_share:.2%}",
            f"Исключено аномальных профилей: {self.profiles_removed_share:.2%} "
            f"(в т.ч. с отрицательной выручкой: {getattr(self, 'negative_profiles_removed', 0)})",
            "",
            "--- Ключевые показатели ---",
            f"Пользователей в выборке: {profiles.shape[0]}",
            f"Средняя выручка с заказа: {profiles['avg_revenue_rub'].mean():.2f} руб.",
            f"Доля пользователей с 2+ заказами: {profiles['is_two'].mean():.2%}",
            f"Медиана числа заказов: {profiles['orders_count'].median():.0f}",
            "",
            "--- Retention по сегментам ---",
        ]

        for col, table in self.retention_by_segments().items():
            best = table.iloc[0]
            lines.append(
                f"  {col}: лидер — {best[col]} ({best['retention']:.1%}, "
                f"пользователей: {best['users']})"
            )

        lines += ["", "--- Проверка гипотез ---"]
        for name, text in hypotheses.items():
            lines.append(f"  {name}: {text}")

        lines += [
            "",
            "--- Корреляция phi_k с числом заказов ---",
            *(f"  {name}: {value:.2f}" for name, value in top_corr.items()),
            "",
            "--- Рекомендации маркетингу ---",
            "  1. Запускать триггерные коммуникации в первые 7-10 дней после первой покупки:",
            "     средний интервал между заказами наиболее связан с повторными заказами.",
            "  2. Устройство, регион и тип первого мероприятия слабо влияют на возврат —",
            "     усиливать стоит не каналы входа, а удержание после первой покупки.",
            "  3. Прогнозные модели возврата стоит строить на поведении и выручке,",
            "     а не только на признаках первого заказа.",
            "=" * 60,
        ]
        return "\n".join(lines)
