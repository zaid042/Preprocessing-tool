import numpy as np
import pandas as pd
import pytest

from preprocessing_tool import DataProfiler


@pytest.fixture
def messy_df():
    return pd.DataFrame(
        {
            "age": [25, 30, np.nan, 40, 25, 25],
            "city": ["Mumbai", "Pune", "Mumbai", None, "Mumbai", "Mumbai"],
            "const": [1, 1, 1, 1, 1, 1],
        }
    )


def test_overview(messy_df):
    o = DataProfiler(messy_df).overview()
    assert o["rows"] == 6
    assert o["columns"] == 3
    assert o["duplicate_rows"] == 2


def test_missing(messy_df):
    m = DataProfiler(messy_df).missing()
    assert m.loc["age", "missing"] == 1
    assert m.loc["city", "missing"] == 1


def test_warnings(messy_df):
    text = " ".join(DataProfiler(messy_df).warnings())
    assert "'const' is constant" in text
    assert "duplicate" in text


def test_missing_threshold():
    df = pd.DataFrame({"a": [1, None, None, None]})
    assert any("missing" in w for w in DataProfiler(df).warnings())


def test_summary_runs(messy_df):
    assert "DATA PROFILE" in DataProfiler(messy_df).summary()


def test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        DataProfiler([1, 2, 3])
        
def test_issues_are_structured(messy_df):
    kinds = {i["kind"] for i in DataProfiler(messy_df).issues()}
    assert {"constant", "duplicates"} <= kinds


def test_unhashable_cells():
    df = pd.DataFrame({"a": [[1], [1], [2]], "b": [1, 2, 3]})
    assert DataProfiler(df).overview()["duplicate_rows"] == 0


def test_empty_dataframe():
    assert DataProfiler(pd.DataFrame({"a": []})).issues() == []


def test_rejects_bad_settings():
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError):
        DataProfiler(df, missing_threshold=2)
    with pytest.raises(ValueError):
        DataProfiler(df, high_cardinality=0)


def test_rejects_duplicate_columns():
    df = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(ValueError):
        DataProfiler(df)