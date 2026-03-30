from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np


def print_class_distribution(name: str, y: np.ndarray) -> None:
    """Print class counts and percentages for a label array."""
    print(f"\n=== {name} ===")
    n = len(y)
    if n == 0:
        print("No samples.")
        return

    counts = Counter(y.tolist())
    print(f"Total samples: {n}")
    for cls, cnt in sorted(counts.items(), key=lambda x: x[0]):
        pct = 100.0 * cnt / n
        print(f"  Class {cls}: {cnt} ({pct:.2f}%)")


def print_unique_counts(name: str, y: np.ndarray) -> None:
    """Print np.unique(y, return_counts=True) in a readable way."""
    unique_labels, counts = np.unique(y, return_counts=True)
    print(f"{name} np.unique(y, return_counts=True):")
    print("  labels:", unique_labels)
    print("  counts:", counts)


def main() -> None:
    # Add src to path so we can import the local package
    import sys

    project_root = Path(__file__).parent
    src_path = project_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from ecg_arrhythmia.data.dataset import (  # type: ignore[import-untyped]
        build_record_beat_dataset,
        build_train_val_test_splits,
        get_fixed_split_record_ids,
    )

    db_path = (
        project_root
        / "data"
        / "mit-bih-arrhythmia-database-1.0.0"
        / "mit-bih-arrhythmia-database-1.0.0"
    )

    print("Using database path:", db_path)

    # 1) Quick check on a single record
    # Accepts canonical id or alias like "x_108"
    record_name = "x_108"
    print(f"\n=== Single-record dataset check: {record_name} ===")
    X_rec, y_rec = build_record_beat_dataset(record_name, db_path)
    print("X_rec shape:", X_rec.shape)
    print("y_rec shape:", y_rec.shape)
    print_unique_counts(f"Record {record_name}", y_rec)
    print_class_distribution(f"Record {record_name}", y_rec)

    # 2) Full train/val/test split check
    print("\n=== Train / Validation / Test split check (fixed JSON policy) ===")
    train_record_ids, val_record_ids, test_record_ids = get_fixed_split_record_ids(db_path)
    print(f"Train records ({len(train_record_ids)}): {train_record_ids}")
    print(f"Validation records ({len(val_record_ids)}): {val_record_ids}")
    print(f"Test records ({len(test_record_ids)}): {test_record_ids}")

    X_train, y_train, X_val, y_val, X_test, y_test = build_train_val_test_splits(db_path)

    print("X_train shape:", X_train.shape)
    print("X_val shape:", X_val.shape)
    print("X_test shape:", X_test.shape)

    n_total = len(y_train) + len(y_val) + len(y_test)
    if n_total > 0:
        print(
            f"Split (by beats): "
            f"train={len(y_train)} ({100.0 * len(y_train) / n_total:.2f}%), "
            f"val={len(y_val)} ({100.0 * len(y_val) / n_total:.2f}%), "
            f"test={len(y_test)} ({100.0 * len(y_test) / n_total:.2f}%)"
        )

    print_class_distribution("Train set", y_train)
    print_class_distribution("Validation set", y_val)
    print_class_distribution("Test set", y_test)


if __name__ == "__main__":
    main()

