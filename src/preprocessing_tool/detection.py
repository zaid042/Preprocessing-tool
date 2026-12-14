import pandas as pd
from pandas.api import types as ptypes

MAX_SAMPLE_ROWS = 10_000


def detect_column_types(df, text_min_avg_len=30, sample_size=MAX_SAMPLE_ROWS, seed=42):
    # Input validation
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if not isinstance(text_min_avg_len, (int, float)) or text_min_avg_len < 0:
        raise ValueError("text_min_avg_len must be a non-negative number")
    if not isinstance(sample_size, int) or sample_size <= 0:
        raise ValueError("sample_size must be a positive integer")
    if df.columns.duplicated().any():
        raise ValueError("DataFrame has duplicate column names")


    result = {}
    for col in df.columns:
        s = df[col]
        if ptypes.is_bool_dtype(s):
            result[col] = "boolean"
        elif ptypes.is_datetime64_any_dtype(s):
            result[col] = "datetime"
        elif ptypes.is_numeric_dtype(s):
            result[col] = "numeric"
        else:
            s = s.dropna()
            # Bound memory/CPU: only inspect a sample
            if len(s) > sample_size:
                s = s.sample(n=sample_size, random_state=seed)
            values = s.astype(str)
            if len(values) == 0:
                result[col] = "categorical"
            else:
                avg_len = values.str.len().mean()
                unique_ratio = values.nunique() / len(values)
                if avg_len >= text_min_avg_len and unique_ratio > 0.5:
                    result[col] = "text"
                else:
                    result[col] = "categorical"
    return result