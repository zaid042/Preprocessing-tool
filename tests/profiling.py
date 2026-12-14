from __future__ import annotations

from functools import cached_property

import pandas as pd

from .detection import detect_column_types


class DataProfiler:
    """Profile a DataFrame: overview, missing values, and data-quality warnings.

    Results are cached, so create a new profiler if you modify the DataFrame.
    """

    def __init__(self, df: pd.DataFrame, high_cardinality: int = 50,
                 missing_threshold: float = 0.4):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame")
        if not 0 <= missing_threshold <= 1:
            raise ValueError("missing_threshold must be between 0 and 1")
        if high_cardinality < 1:
            raise ValueError("high_cardinality must be >= 1")
        if df.columns.duplicated().any():
            raise ValueError("df has duplicate column names")

        self.df = df
        self.high_cardinality = high_cardinality
        self.missing_threshold = missing_threshold
        self.types = detect_column_types(df)

    # ---------- cached building blocks ----------
    @cached_property
    def _duplicate_count(self) -> int:
        try:
            return int(self.df.duplicated().sum())
        except TypeError:  # unhashable cells (lists, dicts)
            return int(self.df.astype(str).duplicated().sum())

    @cached_property
    def _unique_counts(self) -> pd.Series:
        def safe_nunique(s: pd.Series) -> int:
            try:
                return int(s.nunique(dropna=True))
            except TypeError:
                return int(s.astype(str).nunique())
        return self.df.apply(safe_nunique)

    @cached_property
    def _missing_counts(self) -> pd.Series:
        return self.df.isna().sum()

    # ---------- public API ----------
    def overview(self) -> dict:
        return {
            "rows": len(self.df),
            "columns": self.df.shape[1],
            "duplicate_rows": self._duplicate_count,
            "column_types": self.types,
        }

    def missing(self) -> pd.DataFrame:
        count = self._missing_counts
        pct = (count / max(len(self.df), 1) * 100).round(2)
        out = pd.DataFrame({"missing": count, "missing_pct": pct})
        return out.sort_values("missing", ascending=False)

    def issues(self) -> list[dict]:
        """Structured findings, so other modules can act on them."""
        found = []
        n_rows = len(self.df)
        if n_rows == 0:
            return found

        for col in self.df.columns:
            unique = int(self._unique_counts[col])
            miss = self._missing_counts[col] / n_rows

            if unique <= 1:
                found.append({"column": col, "kind": "constant", "value": unique})
            if miss > self.missing_threshold:
                found.append({"column": col, "kind": "high_missing", "value": float(miss)})
            if self.types.get(col) == "categorical" and unique > self.high_cardinality:
                found.append({"column": col, "kind": "high_cardinality", "value": unique})

        if self._duplicate_count:
            found.append({"column": None, "kind": "duplicates", "value": self._duplicate_count})
        return found

    def warnings(self) -> list[str]:
        messages = {
            "constant": lambda i: f"'{i['column']}' is constant (one value or empty).",
            "high_missing": lambda i: f"'{i['column']}' has {i['value']:.0%} missing values.",
            "high_cardinality": lambda i: f"'{i['column']}' has high cardinality ({i['value']} unique values).",
            "duplicates": lambda i: f"{i['value']} duplicate row(s) found.",
        }
        return [messages[i["kind"]](i) for i in self.issues()]

    def summary(self) -> str:
        o = self.overview()
        lines = [
            "=== DATA PROFILE ===",
            f"Rows: {o['rows']}   Columns: {o['columns']}",
            f"Duplicate rows: {o['duplicate_rows']}",
            "",
            "-- Column types --",
            *(f"  {col}: {kind}" for col, kind in o["column_types"].items()),
            "",
            "-- Missing values --",
            self.missing().to_string(),
            "",
            "-- Warnings --",
        ]
        warns = self.warnings()
        lines += [f"  ! {w}" for w in warns] if warns else ["  None"]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"DataProfiler(rows={len(self.df)}, columns={self.df.shape[1]})"