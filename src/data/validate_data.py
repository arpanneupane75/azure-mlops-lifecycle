import pandas as pd


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate dataset before model training."""

    # Check dataset is not empty
    if df.empty:
        raise ValueError("Dataset is empty.")

    # Check required target column
    if "target" not in df.columns:
        raise ValueError("Target column is missing.")

    # Check missing values
    if df.isnull().sum().sum() > 0:
        raise ValueError("Dataset contains missing values.")

    # Check duplicate rows
    if df.duplicated().sum() > 0:
        raise ValueError("Dataset contains duplicate rows.")

    # Check target values
    if not set(df["target"].unique()).issubset({0, 1}):
        raise ValueError("Invalid target values.")

    # Check numerical features
    features = df.drop(columns=["target"])

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in features.dtypes
    ):
        raise ValueError("Non-numeric features detected.")

    print("Dataset validation passed.")