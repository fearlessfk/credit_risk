import pandas as pd
import pytest

from src.data_loader import REQUIRED_COLS, load_credit_data


def _write_csv(tmp_path, cols, rows):
    p = tmp_path / 'mini.csv'
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(p, index=False)
    return p


def test_load_parses_issue_d(tmp_path):
    cols = sorted(REQUIRED_COLS)
    rows = [[0] * len(cols)]
    p = _write_csv(tmp_path, cols, rows)
    df = load_credit_data(p)
    assert str(df['issue_d'].dtype).startswith('datetime')


def test_load_raises_on_missing_required_col(tmp_path):
    cols = sorted(REQUIRED_COLS - {'fico_n'})      # 故意缺 fico_n
    rows = [[0] * len(cols)]
    p = _write_csv(tmp_path, cols, rows)
    with pytest.raises(ValueError, match='fico_n'):
        load_credit_data(p)


def test_load_raises_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_credit_data(tmp_path / 'nope.csv')


def test_load_skips_validation_with_empty_set(tmp_path):
    p = _write_csv(tmp_path, ['a'], [[1]])
    df = load_credit_data(p, required_cols=set())
    assert list(df.columns) == ['a']
