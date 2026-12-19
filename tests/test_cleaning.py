import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from preprocessing_tool import DuplicateRemover, MissingValueImputer


# ---------- DuplicateRemover ----------

def test_removes_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    step = DuplicateRemover().fit(df)
    out = step.transform(df)
    assert len(out) == 2
    assert step.log_ == ["Removed 1 duplicate row(s) out of 3"]


def test_original_not_changed():
    df = pd.DataFrame({"a": [1, 1, 2]})
    DuplicateRemover().fit(df).transform(df)
    assert len(df) == 3


def test_subset():
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "y", "z"]})
    out = DuplicateRemover(subset=["a"]).fit(df).transform(df)
    assert len(out) == 2


def test_bad_keep_value():
    with pytest.raises(ValueError):
        DuplicateRemover(keep="middle").fit(pd.DataFrame({"a": [1]}))


def test_unknown_subset_column():
    with pytest.raises(ValueError):
        DuplicateRemover(subset=["zzz"]).fit(pd.DataFrame({"a": [1]}))


def test_clone_works():
    step = DuplicateRemover(subset=("a", "b"))
    assert clone(step).get_params()["subset"] == ("a", "b")


def test_string_subset():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [1, 2, 3]})
    assert len(DuplicateRemover(subset="a").fit(df).transform(df)) == 2


def test_ratio_guard():
    df = pd.DataFrame({"a": [1, 1, 1, 1]})
    with pytest.raises(ValueError):
        DuplicateRemover(max_rows_removed_ratio=0.5).fit(df).transform(df)


def test_empty_dataframe():
    df = pd.DataFrame({"a": []})
    assert len(DuplicateRemover().fit(df).transform(df)) == 0


# ---------- MissingValueImputer ----------

@pytest.fixture
def gap_df():
    return pd.DataFrame(
        {
            "age": [20, np.nan, 30, 100],
            "city": ["Mumbai", "Pune", None, "Mumbai"],
        }
    )


def test_median_is_default(gap_df):
    out = MissingValueImputer().fit(gap_df).transform(gap_df)
    assert out.loc[1, "age"] == 30


def test_mean_strategy(gap_df):
    out = MissingValueImputer(numeric_strategy="mean").fit(gap_df).transform(gap_df)
    assert out.loc[1, "age"] == 50


def test_most_frequent_city(gap_df):
    out = MissingValueImputer().fit(gap_df).transform(gap_df)
    assert out.loc[2, "city"] == "Mumbai"


def test_constant_strategy(gap_df):
    step = MissingValueImputer(categorical_strategy="constant", constant_value="Unknown")
    assert step.fit(gap_df).transform(gap_df).loc[2, "city"] == "Unknown"


def test_no_leakage():
    train = pd.DataFrame({"age": [10, 20, 30]})
    test = pd.DataFrame({"age": [np.nan, 1000]})
    out = MissingValueImputer().fit(train).transform(test)
    assert out.loc[0, "age"] == 20  # median of TRAIN, not of test


def test_imputer_original_not_changed(gap_df):
    MissingValueImputer().fit(gap_df).transform(gap_df)
    assert gap_df["age"].isna().sum() == 1


def test_log_mentions_column(gap_df):
    step = MissingValueImputer().fit(gap_df)
    step.transform(gap_df)
    assert any("'age'" in m for m in step.log_)


def test_bad_strategy(gap_df):
    with pytest.raises(ValueError):
        MissingValueImputer(numeric_strategy="max").fit(gap_df)


def test_unknown_column(gap_df):
    with pytest.raises(ValueError):
        MissingValueImputer(columns=["zzz"]).fit(gap_df)


def test_imputer_clone_works():
    step = MissingValueImputer(columns=("age",))
    assert clone(step).get_params()["columns"] == ("age",)