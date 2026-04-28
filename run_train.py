"""
run_train.py — главный цикл обучения.

Улучшения по сравнению с оригиналом:
  - warm_start: модель передаётся между итерациями и дообучается
  - ансамбль: предсказание = среднее последних ENSEMBLE_K моделей
  - метрики считаются для одиночной модели И для ансамбля отдельно

Запуск:
    python run_train.py                    # 20 итераций
    python run_train.py --iterations 50
    python run_train.py --iterations 0     # бесконечно (Ctrl+C)
"""

import argparse
import time
import os
import pandas as pd
import numpy as np
from datetime import datetime
import joblib

from split_dataset import split_dataset, TRAIN_FILE, TEST_FILE
from price_predictor import load_dataset, train_and_evaluate, prepare_X_y

# ── Настройки ─────────────────────────────────────────────────────────────────

SAVE_EVERY     = 5
ENSEMBLE_K     = 5
OUTPUT_DIR     = "results"
CHECKPOINT_DIR = "checkpoint"
INFINITE       = 0

CHECKPOINT_MODEL    = os.path.join(CHECKPOINT_DIR, "warm_model.joblib")
CHECKPOINT_ENCODERS = os.path.join(CHECKPOINT_DIR, "encoders.joblib")
CHECKPOINT_POOL     = os.path.join(CHECKPOINT_DIR, "model_pool.joblib")
CHECKPOINT_META     = os.path.join(CHECKPOINT_DIR, "meta.joblib")


# ── Вспомогательные функции ───────────────────────────────────────────────────

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_checkpoint(warm_model, warm_encoders, model_pool, iteration, history, best):
    ensure_dir(CHECKPOINT_DIR)
    joblib.dump(warm_model,    CHECKPOINT_MODEL)
    joblib.dump(warm_encoders, CHECKPOINT_ENCODERS)
    joblib.dump(model_pool,    CHECKPOINT_POOL)
    joblib.dump({"iteration": iteration, "history": history, "best": best}, CHECKPOINT_META)
    print(f"    Чекпоинт сохранён (итерация {iteration})")


def load_checkpoint():
    """Загружает чекпоинт если он есть. Возвращает (model, encoders, pool, iteration, history, best) или None."""
    if not all(os.path.exists(p) for p in [CHECKPOINT_MODEL, CHECKPOINT_ENCODERS, CHECKPOINT_POOL, CHECKPOINT_META]):
        return None
    warm_model    = joblib.load(CHECKPOINT_MODEL)
    warm_encoders = joblib.load(CHECKPOINT_ENCODERS)
    model_pool    = joblib.load(CHECKPOINT_POOL)
    meta          = joblib.load(CHECKPOINT_META)
    print(f"    Чекпоинт загружен — продолжаем с итерации {meta['iteration'] + 1}")
    return warm_model, warm_encoders, model_pool, meta["iteration"], meta["history"], meta["best"]


def fmt_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}с"
    return f"{int(seconds // 60)}м {int(seconds % 60)}с"


def print_header(iteration: int, total):
    bar = "═" * 50
    print(f"\n{bar}")
    print(f"  ИТЕРАЦИЯ {iteration}" + (f" / {total}" if total != INFINITE else " (∞)"))
    print(bar)


def print_metrics(label: str, mae: float, rmse: float, r2: float):
    print(f"  {label:<10} │ MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")


def ensemble_predict(models: list, encoders: dict, test_df: pd.DataFrame) -> np.ndarray:
    """Среднее предсказание по списку моделей."""
    X_test, _, _ = prepare_X_y(test_df, encoders=encoders, fit=False)
    preds = np.array([m.predict(X_test) for m in models])
    return preds.mean(axis=0)


def save_predictions(test_df: pd.DataFrame,
                     y_pred_single: np.ndarray,
                     y_pred_ensemble: np.ndarray | None,
                     y_test: np.ndarray | None,
                     iteration: int, output_dir: str):
    out = test_df.copy()
    out["pred_single"]   = np.round(y_pred_single, 4)
    if y_pred_ensemble is not None:
        out["pred_ensemble"] = np.round(y_pred_ensemble, 4)
    if y_test is not None:
        out["error_single"]   = np.round(out["pred_single"] - y_test, 4)
        out["abs_error_single"] = out["error_single"].abs()
        if y_pred_ensemble is not None:
            out["error_ensemble"]   = np.round(out["pred_ensemble"] - y_test, 4)
            out["abs_error_ensemble"] = out["error_ensemble"].abs()

    filename = os.path.join(output_dir, f"predictions_iter_{iteration:03d}.csv")
    out.to_csv(filename, index=False)
    print(f"   Сохранено: {filename}  ({len(out)} строк)")
    return filename


def save_history(history: list[dict], output_dir: str):
    filename = os.path.join(output_dir, "training_history.csv")
    pd.DataFrame(history).to_csv(filename, index=False)
    print(f"   История метрик → {filename}")
    return filename


# ── Главный цикл ──────────────────────────────────────────────────────────────

def run(iterations: int):
    ensure_dir(OUTPUT_DIR)

    total_label = iterations if iterations != INFINITE else "∞"
    start_total = time.time()

    print(f"\n Запуск тренировочного цикла")
    print(f"   Итераций    : {total_label}")
    print(f"   Ансамбль    : последние {ENSEMBLE_K} моделей")
    print(f"   Сохранение  : каждые {SAVE_EVERY} итерации")
    print(f"   Результаты  : ./{OUTPUT_DIR}/\n")

    # ── Загрузка чекпоинта или старт с нуля ──────────────────────────────────
    checkpoint = load_checkpoint()
    if checkpoint:
        warm_model, warm_encoders, model_pool, iteration, history, best = checkpoint
    else:
        warm_model, warm_encoders, model_pool = None, None, []
        iteration, history, best = 0, [], None

    try:
        while True:
            iteration += 1
            if iterations != INFINITE and iteration > iterations:
                break

            print_header(iteration, total_label)
            t0 = time.time()

            # 1. Новый сплит
            print(f"\n   Сплит датасета (seed={iteration})...")
            try:
                n_train, n_test = split_dataset(seed=iteration)
                print(f"     train={n_train}, test={n_test}")
            except FileNotFoundError as e:
                print(f"   {e}")
                break

            # 2. Загрузка
            train_df = load_dataset(TRAIN_FILE)
            test_df  = load_dataset(TEST_FILE)

            # 3. Обучение с warm_start (передаём прошлую модель)
            print(f"   Обучение (warm_start={warm_model is not None})...")
            result = train_and_evaluate(
                train_df, test_df,
                existing_model=warm_model,
                existing_encoders=warm_encoders,
            )

            # Обновляем состояние для следующей итерации
            warm_model    = result["model"]
            warm_encoders = result["encoders"]

            # 4. Ансамбль — добавляем модель в пул, берём последние K
            model_pool.append(result["model"])
            recent_models = model_pool[-ENSEMBLE_K:]
            y_ens = ensemble_predict(recent_models, warm_encoders, test_df)

            elapsed = time.time() - t0

            # 5. Вывод метрик
            print(f"\n   Метрики итерации #{iteration}")
            print(f"  {'─'*50}")
            print_metrics("TRAIN", result["train_mae"], result["train_rmse"], result["train_r2"])
            if "test_mae" in result:
                print_metrics("TEST single", result["test_mae"], result["test_rmse"], result["test_r2"])

                y_test = result["y_test"]
                from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
                ens_mae  = mean_absolute_error(y_test, y_ens)
                ens_rmse = mean_squared_error(y_test, y_ens) ** 0.5
                ens_r2   = r2_score(y_test, y_ens)
                print_metrics(f"TEST ens({len(recent_models)})", ens_mae, ens_rmse, ens_r2)
            print(f"  {'─'*50}")
            print(f"   Время итерации: {fmt_time(elapsed)}")

            # 6. История
            row = {
                "iteration":  iteration,
                "timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "n_train":    n_train,
                "n_test":     n_test,
                "train_mae":  round(result["train_mae"],  4),
                "train_rmse": round(result["train_rmse"], 4),
                "train_r2":   round(result["train_r2"],   4),
                "elapsed_s":  round(elapsed, 2),
                "ensemble_size": len(recent_models),
            }
            if "test_mae" in result:
                row.update({
                    "test_mae":      round(result["test_mae"],  4),
                    "test_rmse":     round(result["test_rmse"], 4),
                    "test_r2":       round(result["test_r2"],   4),
                    "ens_mae":       round(ens_mae,  4),
                    "ens_rmse":      round(ens_rmse, 4),
                    "ens_r2":        round(ens_r2,   4),
                })
            history.append(row)

            # 7. Лучшая (по ансамблю, когда он уже набрал хотя бы 2 модели)
            track_mae = ens_mae if len(recent_models) >= 2 else result.get("test_mae", float("inf"))
            if best is None or track_mae < best.get("track_mae", float("inf")):
                best = {"iteration": iteration, "track_mae": track_mae, **row}
                print(f"   Новый лучший результат! (ens_MAE={track_mae:.4f})")

            # 8. Сохранение каждые SAVE_EVERY
            if iteration % SAVE_EVERY == 0:
                save_predictions(
                    test_df,
                    result["y_pred_test"],
                    y_ens,
                    result.get("y_test"),
                    iteration, OUTPUT_DIR,
                )
                save_history(history, OUTPUT_DIR)
                save_checkpoint(warm_model, warm_encoders, model_pool, iteration, history, best)

    except KeyboardInterrupt:
        print(f"\n\n⚠  Прервано пользователем на итерации {iteration}")
        save_checkpoint(warm_model, warm_encoders, model_pool, iteration, history, best)

    # ── Финальное сохранение ──────────────────────────────────────────────────
    print(f"\n{'═'*50}")
    print(f"  ФИНАЛ")
    print(f"{'═'*50}")

    if history:
        if iteration % SAVE_EVERY != 0 and warm_model is not None:
            try:
                test_df  = load_dataset(TEST_FILE)
                train_df = load_dataset(TRAIN_FILE)
                result   = train_and_evaluate(train_df, test_df,
                                              existing_model=warm_model,
                                              existing_encoders=warm_encoders)
                y_ens = ensemble_predict(model_pool[-ENSEMBLE_K:], warm_encoders, test_df)
                save_predictions(test_df, result["y_pred_test"], y_ens,
                                 result.get("y_test"), iteration, OUTPUT_DIR)
            except Exception as e:
                print(f"   Финальное сохранение не удалось: {e}")

        save_history(history, OUTPUT_DIR)

        total_time = time.time() - start_total
        print(f"\n  Всего итераций : {len(history)}")
        print(f"  Общее время    : {fmt_time(total_time)}")

        if best:
            print(f"\n   Лучшая итерация: #{best['iteration']}")
            if "ens_mae" in best:
                print(f"     Ens MAE   = {best['ens_mae']}")
                print(f"     Ens RMSE  = {best['ens_rmse']}")
                print(f"     Ens R²    = {best['ens_r2']}")
    else:
        print("  Нет данных для сохранения.")

    print(f"\n Готово. Результаты в ./{OUTPUT_DIR}/\n")


# ── Точка входа ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Циклическое обучение: warm_start + ансамбль"
    )
    parser.add_argument("--iterations", "-n", type=int, default=0,
                        help="Кол-во итераций (0 = бесконечно)")
    args = parser.parse_args()
    run(args.iterations)