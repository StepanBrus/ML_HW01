"""
Запуск: streamlit run app.py
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="HW1 — стоимость автомобиля",
    page_icon="🚗",
    layout="centered",
)

MODEL_PATH = Path(__file__).with_name("model.pkl")
TRAIN_URL = (
    "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/"
    "main/Hometasks/HT1/cars_train.csv"
)

UNIT_COLUMNS = ["mileage", "engine", "max_power"]

FUEL_OPTIONS = {
    "Дизель": "Diesel",
    "Бензин": "Petrol",
    "Газ (CNG)": "CNG",
    "Газ (LPG)": "LPG",
}
TRANSMISSION_OPTIONS = {
    "Механика": "Manual",
    "Автомат": "Automatic",
}
SELLER_OPTIONS = {
    "Частное лицо": "Individual",
    "Дилер": "Dealer",
    "Дилер с гарантией": "Trustmark Dealer",
}
OWNER_OPTIONS = {
    "Первый владелец": "First Owner",
    "Второй владелец": "Second Owner",
    "Третий владелец": "Third Owner",
    "Четвёртый и более": "Fourth & Above Owner",
    "Тест-драйв": "Test Drive Car",
}


@st.cache_data(show_spinner=False)
def load_train_data() -> pd.DataFrame:
    return pd.read_csv(TRAIN_URL)


@st.cache_resource(show_spinner=False)
def load_bundle() -> dict:
    """Загружает model.pkl и проверяет, что в нём есть всё для инференса."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Не найден {MODEL_PATH.name} рядом с app.py")

    with open(MODEL_PATH, "rb") as file:
        bundle = pickle.load(file)

    if not isinstance(bundle, dict):
        raise TypeError(
            "model.pkl должен быть словарём с model, onehot_encoder, "
            "scaler, medians и encoded_feature_names."
        )

    required = ("model", "onehot_encoder", "scaler", "medians", "encoded_feature_names")
    missing = [key for key in required if key not in bundle]
    if missing:
        raise KeyError("В model.pkl не хватает ключей: " + ", ".join(missing))

    return bundle


def extract_number(series: pd.Series) -> pd.Series:
    """Извлекает первое число из строки, например '1248 CC' -> 1248."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(
        series.astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0],
        errors="coerce",
    )


def prepare_features(raw: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Готовит матрицу признаков в том же порядке, что и при обучении."""
    data = raw.copy()
    data.columns = [str(column).strip() for column in data.columns]

    for column in ("selling_price", "name", "torque"):
        if column in data.columns:
            data = data.drop(columns=column)

    numeric_cols = bundle.get(
        "numeric_cols", ["year", "km_driven", "mileage", "engine", "max_power"]
    )
    categorical_cols = bundle.get(
        "categorical_cols", ["fuel", "seller_type", "transmission", "owner", "seats"]
    )
    raw_order = bundle.get(
        "raw_feature_order",
        [
            "year",
            "km_driven",
            "fuel",
            "seller_type",
            "transmission",
            "owner",
            "mileage",
            "engine",
            "max_power",
            "seats",
        ],
    )

    missing = [column for column in raw_order if column not in data.columns]
    if missing:
        raise ValueError("Не хватает столбцов: " + ", ".join(missing))

    data = data[raw_order].copy()

    for column in UNIT_COLUMNS:
        data[column] = extract_number(data[column])

    medians = bundle["medians"]
    for column in ("mileage", "engine", "max_power", "seats"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data[column] = data[column].fillna(medians[column])

    data["seats"] = data["seats"].astype(int)
    for column, default in (("year", 2014), ("km_driven", 70000)):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data[column] = data[column].fillna(medians.get(column, default)).astype(int)

    for column in ("fuel", "seller_type", "transmission", "owner"):
        data[column] = data[column].astype(str)

    encoded = np.hstack(
        [
            data[numeric_cols].to_numpy(dtype=float),
            bundle["onehot_encoder"].transform(data[categorical_cols]),
        ]
    )
    return bundle["scaler"].transform(encoded)


def predict_price(row: dict, bundle: dict) -> float:
    features = prepare_features(pd.DataFrame([row]), bundle)
    return float(np.clip(bundle["model"].predict(features)[0], 0, None))


def plot_correlation_heatmap(data: pd.DataFrame) -> None:
    numeric = data.copy()
    for column in UNIT_COLUMNS:
        numeric[column] = extract_number(numeric[column])
    numeric = numeric.select_dtypes(include=np.number)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        numeric.corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Тепловая карта корреляций")
    st.pyplot(fig)
    plt.close(fig)


def plot_coefficients(bundle: dict) -> None:
    model = bundle["model"]
    names = bundle["encoded_feature_names"]

    coefficients = pd.Series(model.coef_, index=names)
    top = coefficients.reindex(
        coefficients.abs().sort_values(ascending=False).index
    ).head(15)[::-1]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#c44e52" if value < 0 else "#55a868" for value in top.values]
    ax.barh(top.index, top.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Коэффициенты Ridge (топ-15 по модулю)")
    ax.set_xlabel("Коэффициент")
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    st.title("Предсказание стоимости автомобиля")
    st.caption("")

    try:
        bundle = load_bundle()
    except Exception as exc:
        st.error(f"Не удалось загрузить модель: {exc}")
        st.info(
            "Сохрани model.pkl как словарь с ключами model, onehot_encoder, "
            "scaler, medians, encoded_feature_names."
        )
        st.stop()

    tab_eda, tab_predict, tab_coef = st.tabs(
        ["📊 EDA", "🔮 Прогноз", "⚖️ Коэффициенты"]
    )

    with tab_eda:
        try:
            plot_correlation_heatmap(load_train_data())
        except Exception as exc:
            st.warning(f"Не удалось построить тепловую карту: {exc}")

    with tab_predict:
        with st.form("price_form"):
            col1, col2 = st.columns(2)

            year = col1.selectbox(
                "Год выпуска",
                list(range(2020, 1982, -1)),
                index=5,
            )
            km_driven = col2.number_input(
                "Пробег, км",
                min_value=0,
                max_value=3_000_000,
                value=70_000,
                step=5_000,
            )
            mileage = col1.number_input(
                "Расход топлива, км/л",
                min_value=0.0,
                max_value=50.0,
                value=19.4,
                step=0.1,
            )
            engine = col2.number_input(
                "Объём двигателя, см³",
                min_value=500,
                max_value=5_000,
                value=1_248,
                step=50,
            )
            max_power = col1.number_input(
                "Мощность, л.с.",
                min_value=20.0,
                max_value=600.0,
                value=82.0,
                step=1.0,
            )
            seats = col2.selectbox(
                "Количество мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2
            )

            fuel_label = col1.selectbox("Топливо", list(FUEL_OPTIONS))
            seller_label = col2.selectbox("Продавец", list(SELLER_OPTIONS))
            transmission_label = col1.selectbox(
                "Коробка передач", list(TRANSMISSION_OPTIONS)
            )
            owner_label = col2.selectbox("Владельцев", list(OWNER_OPTIONS))

            submitted = st.form_submit_button("Предсказать цену", type="primary")

        if submitted:
            row = {
                "year": year,
                "km_driven": km_driven,
                "fuel": FUEL_OPTIONS[fuel_label],
                "seller_type": SELLER_OPTIONS[seller_label],
                "transmission": TRANSMISSION_OPTIONS[transmission_label],
                "owner": OWNER_OPTIONS[owner_label],
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "seats": seats,
            }
            try:
                price = predict_price(row, bundle)
                st.metric("Прогноз цены", f"{price:,.0f}")
                alpha = getattr(bundle["model"], "alpha", None)
                if alpha is not None:
                    st.caption(f"")
            except Exception as exc:
                st.error(f"Не удалось сделать прогноз: {exc}")

    with tab_coef:
        if hasattr(bundle["model"], "coef_"):
            plot_coefficients(bundle)
            st.caption("")
        else:
            st.info("У загруженной модели нет коэффициентов coef_.")


if __name__ == "__main__":
    main()
