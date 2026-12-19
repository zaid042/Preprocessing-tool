from collections.abc import Iterable

from .base import BaseStep


class DuplicateRemover(BaseStep):
    """Remove duplicate rows from a DataFrame.

    Parameters
    ----------
    subset : str | sequence of str, optional
        Columns used to identify duplicates. None uses all columns.
    keep : {'first', 'last', False}, default 'first'
        Which duplicate to keep. False drops every duplicated row.
    max_rows_removed_ratio : float, optional
        Safety guard (0-1). If more than this fraction of rows would be
        removed, a ValueError is raised. None disables the check.
    """

    def __init__(self, subset=None, keep="first", max_rows_removed_ratio=None):
        # sklearn rule: only store the arguments, exactly as given
        self.subset = subset
        self.keep = keep
        self.max_rows_removed_ratio = max_rows_removed_ratio

    @staticmethod
    def _normalize_subset(subset):
        if subset is None:
            return None
        if isinstance(subset, str) or not isinstance(subset, Iterable):
            return [subset]
        subset = list(subset)
        if not subset:
            raise ValueError("subset must not be empty; use None for all columns")
        return subset

    def _validate_params(self):
        if not (self.keep in ("first", "last") or self.keep is False):
            raise ValueError(f"keep must be 'first', 'last' or False, got {self.keep!r}")
        ratio = self.max_rows_removed_ratio
        if ratio is not None:
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
                raise TypeError("max_rows_removed_ratio must be a number or None")
            if not 0 <= ratio <= 1:
                raise ValueError("max_rows_removed_ratio must be between 0 and 1")

    def _fit(self, X):
        self._validate_params()
        self.subset_ = self._normalize_subset(self.subset)  # learned in fit
        if self.subset_ is not None:
            missing = [c for c in self.subset_ if c not in X.columns]
            if missing:
                raise ValueError(
                    f"Unknown columns in subset: {missing}. "
                    f"Available columns: {list(X.columns)}"
                )

    def _transform(self, X):
        before = len(X)
        if before == 0:
            self._log("Empty DataFrame: no duplicates to remove")
            return X

        try:
            result = X.drop_duplicates(subset=self.subset_, keep=self.keep)
        except TypeError as exc:
            raise TypeError(
                "Cannot detect duplicates because some columns contain unhashable "
                "values (e.g. lists or dicts). Convert them first or exclude them "
                f"via `subset`. Original error: {exc}"
            ) from exc

        removed = before - len(result)
        ratio = self.max_rows_removed_ratio
        if ratio is not None and removed / before > ratio:
            raise ValueError(
                f"Aborted: removing {removed} of {before} rows "
                f"({removed / before:.1%}) exceeds the limit of {ratio:.1%}. "
                "Check `subset` and `keep`."
            )

        self._log(f"Removed {removed} duplicate row(s) out of {before}")
        return result.reset_index(drop=True)