
import hashlib
import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from src.data.validate_data import validate_dataset


RANDOM_STATE = 42
TEST_SIZE = 0.20


def calculate_file_hash(file_path):
    """Calculate SHA-256 fingerprint of a file."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def split_dataset(df):
    """Validate and split the dataset deterministically."""

    validate_dataset(df)

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def save_splits(
    X_train,
    X_test,
    y_train,
    y_test,
    raw_path,
    output_dir
):
    """Save datasets and reproducibility metadata."""

    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = X_train.copy()
    train_df["target"] = y_train

    test_df = X_test.copy()
    test_df["target"] = y_test

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    metadata = {
        "dataset": "Breast Cancer Wisconsin Diagnostic",
        "source_file": "data/raw/breast_cancer.csv",
        "source_sha256": calculate_file_hash(raw_path),
        "train_sha256": calculate_file_hash(train_path),
        "test_sha256": calculate_file_hash(test_path),
        "total_samples": len(train_df) + len(test_df),
        "training_samples": len(train_df),
        "testing_samples": len(test_df),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratified": True,
        "target_column": "target",
        "feature_columns": list(X_train.columns),
        "training_class_distribution": {
            str(k): int(v)
            for k, v in y_train.value_counts().items()
        },
        "testing_class_distribution": {
            str(k): int(v)
            for k, v in y_test.value_counts().items()
        },
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__
    }

    metadata_path = output_dir / "metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nDatasets saved successfully.")
    print("Training:", train_path)
    print("Testing:", test_path)
    print("Metadata:", metadata_path)


if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]

    raw_path = project_root / "data" / "raw" / "breast_cancer.csv"

    output_dir = project_root / "data" / "processed"

    df = pd.read_csv(raw_path)

    X_train, X_test, y_train, y_test = split_dataset(df)

    print("\nDataset split completed.")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    save_splits(
        X_train,
        X_test,
        y_train,
        y_test,
        raw_path,
        output_dir
    )
