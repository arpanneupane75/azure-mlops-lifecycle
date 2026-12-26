
import pandas as pd
import pytest

from src.data.load_data import load_dataset
from src.data.validate_data import validate_dataset
from src.data.split_data import split_dataset


def test_dataset_loading():

    df = load_dataset()

    assert df.shape == (569, 31)


def test_dataset_validation():

    df = load_dataset()

    validate_dataset(df)


def test_missing_values():

    df = load_dataset()

    df.iloc[0, 0] = None

    with pytest.raises(ValueError, match="missing values"):
        validate_dataset(df)


def test_invalid_target():

    df = load_dataset()

    df.loc[0, "target"] = 5

    with pytest.raises(ValueError, match="Invalid target"):
        validate_dataset(df)


def test_deterministic_split():

    df = load_dataset()

    first = split_dataset(df)
    second = split_dataset(df)

    # Compare training features
    pd.testing.assert_frame_equal(
        first[0].reset_index(drop=True),
        second[0].reset_index(drop=True)
    )

    # Compare testing features
    pd.testing.assert_frame_equal(
        first[1].reset_index(drop=True),
        second[1].reset_index(drop=True)
    )

    # Compare training targets
    pd.testing.assert_series_equal(
        first[2].reset_index(drop=True),
        second[2].reset_index(drop=True)
    )

    # Compare testing targets
    pd.testing.assert_series_equal(
        first[3].reset_index(drop=True),
        second[3].reset_index(drop=True)
    )


def test_split_dimensions():

    df = load_dataset()

    X_train, X_test, y_train, y_test = split_dataset(df)

    assert X_train.shape == (455, 30)
    assert X_test.shape == (114, 30)

    assert y_train.shape == (455,)
    assert y_test.shape == (114,)
