"""
Прогноз стоимости недвижимости с помощью сохранённой модели CatBoost.

Запуск из корневой папки проекта:
    python predict.py
    python predict.py property.json

Формат входных данных см. в property.json.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "catboost_final_model.cbm"
FEATURES_PATH = BASE_DIR / "models" / "model_features.json"

NUMERIC_FEATURES = [
    "beds_model",
    "baths_model",
    "sqft_model",
    "stories_model",
    "year_built",
    "remodel_info_available",
    "lotsize_sqft_model",
    "schools_rating_mean",
    "schools_distance_mean",
    "fireplace_present",
    "beds_was_missing",
    "baths_was_missing",
    "sqft_was_missing",
    "stories_was_missing",
    "sqft_not_applicable",
    "beds_not_applicable",
    "baths_not_applicable",
    "stories_not_applicable",
    "lotsize_info_available",
    "parking_spaces_model",
]

CATEGORICAL_FEATURES = [
    "status_model_raw",
    "propertyType_model_raw",
    "state_model",
    "heating_model_raw",
    "cooling_model_raw",
    "parking_model_raw",
]


def parse_nested(value):
    """Принимает уже разобранный JSON-объект или строковое представление структуры."""
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        # JSON-поля обычно уже разобраны json.load; literal_eval нужен
        # на случай, если вложенная структура передана строкой.
        import ast
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None
    return None


def get_home_fact(home_facts, label):
    """Повторяет извлечение факта по factLabel из ноутбука."""
    if not isinstance(home_facts, dict):
        return None

    facts = home_facts.get("atAGlanceFacts", [])
    if not isinstance(facts, list):
        return None

    for item in facts:
        if not isinstance(item, dict):
            continue
        fact_label = str(item.get("factLabel", "")).strip().lower()
        if fact_label == label.lower():
            value = item.get("factValue")
            if value is None or str(value).strip() == "":
                return None
            return str(value).strip()
    return None


def extract_numeric_value(value):
    """Извлекает первое число; повторяет логику extract_numeric_value."""
    if value is None:
        return np.nan
    value = str(value).strip().lower()
    if value in ["", "no data", "--", "nan", "none"]:
        return np.nan
    value = value.replace(",", "")
    match = re.search(r"\d+(?:\.\d+)?", value)
    return float(match.group()) if match else np.nan


def convert_lotsize_to_sqft(value):
    if value is None:
        return np.nan
    value = str(value).strip().lower()
    if value in ["no data", "--", "", "nan", "none"]:
        return np.nan
    match = re.search(r"\d[\d,]*(?:\.\d+)?", value)
    if not match:
        return np.nan
    number = float(match.group().replace(",", ""))
    if "acre" in value:
        return number * 43560
    return number


def extract_parking_spaces(value):
    if value is None:
        return np.nan
    match = re.search(r"\d+", str(value))
    return float(match.group()) if match else np.nan


def extract_school_ratings(schools):
    values = []
    if not isinstance(schools, list):
        return np.nan

    for school in schools:
        if not isinstance(school, dict):
            continue
        ratings = school.get("rating", [])
        if not isinstance(ratings, list):
            ratings = [ratings]

        for rating in ratings:
            if rating is None:
                continue
            match = re.search(r"\d+(?:\.\d+)?", str(rating))
            if match:
                value = float(match.group())
                if value <= 10:
                    values.append(value)

    return float(np.mean(values)) if values else np.nan


def extract_school_distances(schools):
    values = []
    if not isinstance(schools, list):
        return np.nan

    for school in schools:
        if not isinstance(school, dict):
            continue
        data = school.get("data", {})
        if not isinstance(data, dict):
            continue

        for key, distances in data.items():
            if "distance" not in str(key).lower():
                continue
            if not isinstance(distances, list):
                distances = [distances]

            for distance in distances:
                if distance is None:
                    continue
                match = re.search(
                    r"\d+(?:\.\d+)?",
                    str(distance).replace(",", "")
                )
                if match:
                    values.append(float(match.group()))

    return float(np.mean(values)) if values else np.nan


def normalize_category(value, upper=False):
    if value is None:
        return "unknown"
    value = str(value).strip()
    if value.lower() in ["", "nan", "<na>", "none", "no data"]:
        return "unknown"
    return value.upper() if upper else value.lower()


def build_features(raw):
    """Преобразует один объект с исходными полями в 26 признаков модели."""
    home_facts = parse_nested(raw.get("homeFacts"))
    schools = parse_nested(raw.get("schools"))

    # Числовые характеристики из исходных полей.
    beds = extract_numeric_value(raw.get("beds"))
    baths = extract_numeric_value(raw.get("baths"))
    sqft = extract_numeric_value(raw.get("sqft"))
    stories = extract_numeric_value(raw.get("stories"))

    # Очистка значений в соответствии с ноутбуком.
    if not (0 <= beds <= 20):
        beds = np.nan
    if not (0 <= baths <= 20):
        baths = np.nan

    beds_raw = raw.get("beds")
    if beds_raw is not None and re.search(
        r"acre|sqft", str(beds_raw), flags=re.IGNORECASE
    ):
        beds = np.nan

    if not (0 < sqft <= 20000):
        sqft = np.nan
    if not (stories > 0):
        stories = np.nan

    # Факты из homeFacts.
    year_built_raw = get_home_fact(home_facts, "Year built")
    remodeled_year = get_home_fact(home_facts, "Remodeled year")
    heating = get_home_fact(home_facts, "Heating")
    cooling = get_home_fact(home_facts, "Cooling")
    parking_raw = get_home_fact(home_facts, "Parking")
    lotsize_raw = get_home_fact(home_facts, "lotsize")

    year_match = (
        re.search(r"(\d{4})", str(year_built_raw))
        if year_built_raw is not None else None
    )
    year_built = float(year_match.group(1)) if year_match else np.nan
    if year_built < 1800:
        year_built = np.nan

    remodel_info_available = int(remodeled_year is not None)

    lotsize_sqft = convert_lotsize_to_sqft(lotsize_raw)
    parking_spaces = extract_parking_spaces(parking_raw)

    # Тип недвижимости и признак земельного участка.
    property_type = normalize_category(raw.get("propertyType"))
    is_land = bool(re.search(
        r"\bland\b|\blot\b|lot/land|lots\s*&\s*land|vacant land",
        property_type,
        flags=re.IGNORECASE
    ))

    lotsize_threshold = 100 * 43560
    if lotsize_sqft > lotsize_threshold and not is_land:
        lotsize_sqft = np.nan

    lotsize_info_available = int(not pd.isna(lotsize_sqft))

    # Очистка парковочных мест: в ноутбуке исключаются значения >= 90.
    if parking_spaces >= 90:
        parking_spaces = np.nan

    # Числовые признаки.
    features = {
        "beds_model": beds,
        "baths_model": baths,
        "sqft_model": sqft,
        "stories_model": stories,
        "year_built": year_built,
        "remodel_info_available": remodel_info_available,
        "lotsize_sqft_model": lotsize_sqft,
        "schools_rating_mean": extract_school_ratings(schools),
        "schools_distance_mean": extract_school_distances(schools),
        # В ноутбуке используется notna() исходного fireplace,
        # поэтому здесь сохраняется та же логика.
        "fireplace_present": int(raw.get("fireplace") is not None),
        "beds_was_missing": int(raw.get("beds") is None),
        "baths_was_missing": int(raw.get("baths") is None),
        "sqft_was_missing": int(raw.get("sqft") is None),
        "stories_was_missing": int(raw.get("stories") is None),
        "sqft_not_applicable": int(is_land),
        "beds_not_applicable": int(is_land),
        "baths_not_applicable": int(is_land),
        "stories_not_applicable": int(is_land),
        "lotsize_info_available": lotsize_info_available,
        "parking_spaces_model": parking_spaces,
        "status_model_raw": normalize_category(raw.get("status")),
        "propertyType_model_raw": property_type,
        "state_model": normalize_category(raw.get("state"), upper=True),
        "heating_model_raw": normalize_category(heating),
        "cooling_model_raw": normalize_category(cooling),
        "parking_model_raw": normalize_category(parking_raw),
    }

    return features


def main():
    parser = argparse.ArgumentParser(
        description="Прогноз стоимости недвижимости с помощью CatBoost."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="property.json",
        help="Путь к JSON-файлу с характеристиками объекта."
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = Path.cwd() / input_path

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Не найдена модель: {MODEL_PATH}\n"
            "Убедитесь, что predict.py находится в корне проекта "
            "и файл модели лежит в папке models."
        )
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Не найден список признаков: {FEATURES_PATH}"
        )
    if not input_path.exists():
        raise FileNotFoundError(f"Не найден входной файл: {input_path}")

    with input_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)

    if not isinstance(raw, dict):
        raise ValueError("JSON должен содержать один объект недвижимости.")

    with FEATURES_PATH.open("r", encoding="utf-8") as file:
        feature_order = json.load(file)

    features = build_features(raw)
    X_new = pd.DataFrame([features])

    # Строго сохраняем порядок и набор признаков, использованные при обучении.
    missing = [col for col in feature_order if col not in X_new.columns]
    if missing:
        raise ValueError(f"Не удалось сформировать признаки: {missing}")

    X_new = X_new[feature_order].copy()

    for col in NUMERIC_FEATURES:
        if col in X_new.columns:
            X_new[col] = pd.to_numeric(
                X_new[col], errors="coerce"
            ).astype("float64")

    for col in CATEGORICAL_FEATURES:
        if col in X_new.columns:
            X_new[col] = X_new[col].fillna("unknown").astype(str)

    model = CatBoostRegressor()
    model.load_model(str(MODEL_PATH))

    prediction = float(model.predict(X_new)[0])

    print("\nПрогноз стоимости недвижимости")
    print("-" * 36)
    print(f"Оценочная стоимость: ${prediction:,.2f}")
    print("\nПримечание: это оценка модели, а не официальная оценка "
          "рыночной стоимости.")


if __name__ == "__main__":
    main()
