"""
price_predictor.py — нейросеть для предсказания цены.
Используется как библиотека из run_train.py.

Поддерживает warm_start: если передать существующую модель,
она продолжит обучение с того места где остановилась.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import warnings
warnings.filterwarnings("ignore")


CATEGORICAL_COLUMNS = ["data_source", "collection", "model", "backdrop", "symbol"]
TARGET_COLUMN = "price"


# ── Загрузка датасета ─────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    suffix = p.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".jsonl", ".ndjson"):
        records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return pd.DataFrame(records)

    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return pd.DataFrame(data)
    if isinstance(data, dict):
        return pd.DataFrame([data])
    raise ValueError(f"Неизвестная структура JSON: {path}")


# ── Предобработка ─────────────────────────────────────────────────────────────

def encode_features(df: pd.DataFrame,
                    encoders: dict | None = None,
                    fit: bool = True) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_COLUMNS:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders.get(col)
            if le is None:
                df[col] = 0
            else:
                known = set(le.classes_)
                df[col] = df[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in known else len(le.classes_)
                )
    return df, encoders


def prepare_X_y(df: pd.DataFrame,
                encoders: dict | None = None,
                fit: bool = True) -> tuple[np.ndarray, np.ndarray | None, dict]:
    df, encoders = encode_features(df, encoders=encoders, fit=fit)
    y = df[TARGET_COLUMN].values if TARGET_COLUMN in df.columns else None
    drop = [c for c in [TARGET_COLUMN] if c in df.columns]
    X = df.drop(columns=drop).select_dtypes(include=[np.number])
    return X.values.astype(np.float32), y, encoders


# ── Построение новой модели ───────────────────────────────────────────────────

def build_model() -> Pipeline:
    """
    Создаёт новый пайплайн с warm_start=True.
    warm_start означает: при следующем .fit() модель продолжит
    с текущих весов, а не начнёт заново.
    """
    mlp = MLPRegressor(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        learning_rate_init=1e-3,
        max_iter=200,           # меньше эпох за итерацию — накапливаем постепенно
        warm_start=True,        # ключевое: не сбрасывать веса между итерациями
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        verbose=False,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", mlp),
    ])


# ── Тренировка + оценка ───────────────────────────────────────────────────────

def train_and_evaluate(train_df: pd.DataFrame,
                       test_df: pd.DataFrame,
                       existing_model: Pipeline | None = None,
                       existing_encoders: dict | None = None) -> dict:
    """
    Обучает модель и возвращает словарь с метриками и предсказаниями.

    Если передать existing_model — продолжит обучение с текущих весов (warm_start).
    Если existing_encoders — использует те же энкодеры (важно для консистентности).
    """
    # Энкодеры: фитим заново только если нет существующих
    fit_encoders = existing_encoders is None
    X_train, y_train, encoders = prepare_X_y(
        train_df, encoders=existing_encoders, fit=fit_encoders
    )
    X_test, y_test, _ = prepare_X_y(
        test_df, encoders=encoders, fit=False
    )

    if y_train is None:
        raise ValueError("В train датасете нет колонки 'price'!")

    # Берём существующую модель или создаём новую
    if existing_model is not None:
        model = existing_model
        # Scaler уже обучен — просто трансформируем (не перефитываем!)
        # Иначе MLP получит данные в другом масштабе чем учился раньше
        X_train_scaled = model.named_steps["scaler"].transform(X_train)
    else:
        model = build_model()
        # Новая модель — fitим scaler первый раз
        X_train_scaled = model.named_steps["scaler"].fit_transform(X_train)

    model.named_steps["mlp"].fit(X_train_scaled, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test  = model.predict(X_test)

    result = {
        "model":       model,
        "encoders":    encoders,
        "train_mae":   mean_absolute_error(y_train, y_pred_train),
        "train_rmse":  mean_squared_error(y_train, y_pred_train) ** 0.5,
        "train_r2":    r2_score(y_train, y_pred_train),
        "y_pred_test": y_pred_test,
    }

    if y_test is not None:
        result["test_mae"]  = mean_absolute_error(y_test, y_pred_test)
        result["test_rmse"] = mean_squared_error(y_test, y_pred_test) ** 0.5
        result["test_r2"]   = r2_score(y_test, y_pred_test)
        result["y_test"]    = y_test

    return result