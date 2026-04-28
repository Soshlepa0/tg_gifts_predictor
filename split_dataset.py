"""
split_dataset.py — разбивает clean_market_dataset.json на train (80%) и test (20%).
Можно запускать как скрипт или импортировать функцию split_dataset().
"""

import json
import random

SOURCE_FILE = "clean_market_dataset.json"
TRAIN_FILE  = "train_dataset.json"
TEST_FILE   = "test_dataset.json"


def split_dataset(seed: int | None = None) -> tuple[int, int]:
    """
    Перемешивает и разбивает датасет.
    Возвращает (len(train), len(test)).
    """
    if seed is not None:
        random.seed(seed)

    with open(SOURCE_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    random.shuffle(data)

    split_index = int(len(data) * 0.2)
    test_data  = data[:split_index]
    train_data = data[split_index:]

    with open(TRAIN_FILE, "w", encoding="utf-8") as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)

    with open(TEST_FILE, "w", encoding="utf-8") as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)

    return len(train_data), len(test_data)


if __name__ == "__main__":
    n_train, n_test = split_dataset(seed=42)
    print(f"Total records: {n_train + n_test}")
    print(f"Successfully split!")
    print(f"Training set: {n_train} records → {TRAIN_FILE}")
    print(f"Test set:     {n_test} records  → {TEST_FILE}")