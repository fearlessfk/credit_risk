import numpy as np
import pandas as pd
import pytest

from src.data_quality import DataQualityProfiler, hidden_missing_scan, missing_rate, top1_concentration, unique_count


def test_missing_rate():
    df = pd.DataFrame({'a': [1, np.nan, 3], 'b': [1, 2, 3]})
    assert missing_rate(df)['a'] == pytest.approx(1 / 3)
    assert missing_rate(df)['b'] == 0


def test_unique_count_includes_nan():
    df = pd.DataFrame({'a': [1, 1, np.nan]})
    assert unique_count(df)['a'] == 2                  # dropna=False，NaN 也算一种取值


def test_top1_concentration_zero_variance():
    df = pd.DataFrame({'country': ['US', 'US', 'US']})
    assert top1_concentration(df)['country'] == 1.0


def test_top1_concentration_all_null_returns_nan():
    df = pd.DataFrame({'a': [np.nan, np.nan]})
    assert np.isnan(top1_concentration(df)['a'])       # 全空列 -> NaN


def test_hidden_missing_scan_finds_ni():
    df = pd.DataFrame({'emp_length': ['NI', '5 years', 'NI']})
    assert hidden_missing_scan(df, ['NI'])['emp_length'] == 2


def test_profiler_summary_columns():
    df = pd.DataFrame({'a': [1, 2, 3]})
    summary = DataQualityProfiler(df).summary()
    assert list(summary.columns) == ['missing_rate', 'unique_count', 'top1_concentration']
