import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from preprocessing_tool import BaseStep


class Dummy(BaseStep):
    def _transform(self, X):
        self._log("dummy ran")
        return X


def test_fit_transform_works():
    df = pd.DataFrame({"a": [1, 2]})
    step = Dummy().fit(df)
    out = step.transform(df)
    assert list(out.columns) == ["a"]
    assert step.log_ == ["dummy ran"]


def test_rejects_non_dataframe():
    with pytest.raises(TypeError):
        Dummy().fit([[1, 2]])


def test_transform_before_fit_fails():
    with pytest.raises(NotFittedError):
        Dummy().transform(pd.DataFrame({"a": [1]}))


def test_missing_column_fails():
    step = Dummy().fit(pd.DataFrame({"a": [1], "b": [2]}))
    with pytest.raises(ValueError):
        step.transform(pd.DataFrame({"a": [1]}))