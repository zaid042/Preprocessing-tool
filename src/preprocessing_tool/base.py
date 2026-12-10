import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class BaseStep(BaseEstimator, TransformerMixin):
    """Base class for every preprocessing step: DataFrame in, DataFrame out."""

    # ---------- public API (children don't override these) ----------
    def fit(self, X, y=None):
        self._validate_input(X)
        self.columns_ = list(X.columns)   # learned: columns seen in fit
        self.log_ = []                    # fresh audit trail
        self._fit(X)                      # optional hook for children
        return self

    def transform(self, X):
        check_is_fitted(self, "columns_")          # fit() must be called first
        self._validate_input(X)

        missing = set(self.columns_) - set(X.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        self.log_ = []                             # clean log for this run
        result = self._transform(X.copy())         # copy: never mutate caller's data

        if not isinstance(result, pd.DataFrame):
            raise TypeError(f"{type(self).__name__} must return a DataFrame.")
        return result

    # ---------- hooks for child classes ----------
    def _fit(self, X):
        pass                                       # many steps learn nothing

    def _transform(self, X):
        raise NotImplementedError("Each step must implement _transform().")

    # ---------- helpers ----------
    @staticmethod
    def _validate_input(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")

    def _log(self, message):
        self.log_.append(message)