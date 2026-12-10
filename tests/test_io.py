import pandas as pd
import pytest

from preprocessing_tool import load_data


def test_load_csv(tmp_path):
    p = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(p, index=False)
    assert load_data(p).shape == (2, 1)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_data("does_not_exist.csv")


def test_unsupported_type(tmp_path):
    p = tmp_path / "data.json"
    p.write_text("{}")
    with pytest.raises(ValueError):
        load_data(p)


def test_empty_file(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("")
    with pytest.raises(ValueError):
        load_data(p)


def test_fake_xlsx(tmp_path):
    p = tmp_path / "fake.xlsx"
    p.write_text("this is not a real excel file")
    with pytest.raises(ValueError):
        load_data(p)


def test_outside_allowed_dir(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    p = tmp_path / "b" / "data.csv"
    pd.DataFrame({"x": [1]}).to_csv(p, index=False)
    with pytest.raises(PermissionError):
        load_data(p, allowed_dir=tmp_path / "a")


def test_max_rows(tmp_path):
    p = tmp_path / "data.csv"
    pd.DataFrame({"x": range(5)}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_data(p, max_rows=2)