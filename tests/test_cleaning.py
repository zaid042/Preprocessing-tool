import pandas as pd
import pytest
from sklearn.base import clone

from preprocessing_tool import DuplicateRemover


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