import numpy as np
import pandas as pd
import pytest 

from preprocessing_tool import detect_column_types


def test_detect_types():
    df = pd.DataFrame(
        {
            "age": [25, 30, np.nan],
            "city": ["Mumbai", "Pune", "Mumbai"],
            "flag": [True, False, True],
            "joined": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
            "review": [
                "This product was absolutely wonderful and arrived early",
                "Terrible quality, broke after two days of normal use",
                "Average item, nothing special but works fine for me",
            ],
        }
    )
def test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        detect_column_types([1, 2, 3])


def test_rejects_duplicate_columns():
    df = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(ValueError):
        detect_column_types(df)


def test_rejects_bad_sample_size():
    with pytest.raises(ValueError):
        detect_column_types(pd.DataFrame({"a": [1]}), sample_size=0)


def test_sampling_still_works():
    df = pd.DataFrame({"city": ["Mumbai", "Pune"] * 100})
    assert detect_column_types(df, sample_size=10) == {"city": "categorical"}
    assert detect_column_types(df) == {
        "age": "numeric",
        "city": "categorical",
        "flag": "boolean",
        "joined": "datetime",
        "review": "text",
    }