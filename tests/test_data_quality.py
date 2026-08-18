import numpy as np
import pandas as pd
import pytest

from src.data_quality import DataQualityProfiler, hidden_missing_scan, missing_rate, missing_vs_target, top1_concentration, unique_count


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


def test_missing_vs_target_detects_mnar_signal():
    # 坏客户组的 emp_length 全缺（4/4），好客户组全不缺（0/2）-> gap = 1.0
    df = pd.DataFrame({
        'emp_length': [None, '5y', None, '10y', None, None],
        'fico_n': [700, 680, 650, 720, 690, 660],
        'Default': [1, 0, 1, 0, 1, 1],
    })
    t = missing_vs_target(df, ['emp_length', 'fico_n'])
    assert t.loc['emp_length', 'missing_rate_bad'] == pytest.approx(1.0)
    assert t.loc['emp_length', 'missing_rate_good'] == pytest.approx(0.0)
    assert t.loc['emp_length', 'gap'] == pytest.approx(1.0)       # 坏组缺失显著更高（MNAR）
    assert t.loc['fico_n', 'missing_rate_bad'] == 0.0


def test_missing_vs_target_raises_on_missing_col():
    df = pd.DataFrame({'a': [1], 'Default': [0]})
    with pytest.raises(ValueError, match='not_there'):
        missing_vs_target(df, ['not_there'])
