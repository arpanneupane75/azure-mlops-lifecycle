from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer


def load_dataset() -> pd.DataFrame:
    """Load the Breast Cancer Wisconsin dataset."""

    dataset = load_breast_cancer(as_frame=True)

    df = dataset.frame.copy()

    return df


def save_dataset(df: pd.DataFrame) -> None:
    """Save the raw dataset locally."""

    project_root = Path(__file__).resolve().parents[2]

    data_path = project_root / "data" / "raw"

    data_path.mkdir(parents=True, exist_ok=True)

    df.to_csv(data_path / "breast_cancer.csv", index=False)


if __name__ == "__main__":

    df = load_dataset()

    save_dataset(df)

    print("Dataset downloaded and saved successfully.")
    print(f"Dataset shape: {df.shape}")
    print(df.head())