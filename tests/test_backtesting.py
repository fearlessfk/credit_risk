import numpy as np
import pandas as pd
import pytest

from src.backtesting import rolling_origin_eval


def _panel(n=8000, seed=42):
    """2012-2016 五年数据；fico 信号恒定，违约率逐年抬升（模拟 drift）。"""
    rng = np.random.default_rng(seed)
    years = rng.choice([2012, 2013, 2014, 2015, 2016], size=n,
                       p=[0.15, 0.2, 0.2, 0.2, 0.25])
    fico = rng.uniform(600, 850, n)
    base_p = {2012: 0.10, 2013: 0.12, 2014: 0.15, 2015: 0.18, 2016: 0.22}
    p = np.array([base_p[y] for y in years]) * (1.6 - (fico - 600) / 250)
    y = (rng.uniform(0, 1, n) < p).astype(int)
    return pd.DataFrame({
        'issue_d': pd.to_datetime([f'{y}-06-01' for y in years]),
        'fico_n': fico,
        'loan_amnt': rng.uniform(1000, 30000, n),
        'purpose': rng.choice(['a', 'b'], n),
        'Default': y,
    })


def test_rolling_origin_windows_and_metrics():
    df = _panel()
    bt = rolling_origin_eval(df, ['fico_n', 'loan_amnt'], ['purpose'],
                             first_test_year=2014)
    assert list(bt['test_year']) == [2014, 2015, 2016]      # 3 个窗口
    assert (bt['auc'] > 0.55).all()                          # 信号恒定 → 区分度稳定
    assert (bt['ks'] > 0.1).all()
    # drift 积累：校准缺口逐年扩大（模型不知道违约率在抬升）
    assert bt['gap'].iloc[-1] >= bt['gap'].iloc[0]


def test_rolling_origin_no_lookahead_train_end_year():
    df = _panel()
    bt = rolling_origin_eval(df, ['fico_n'], [], first_test_year=2015)
    assert (bt['train_end_year'] == bt['test_year'] - 1).all()


def test_rolling_origin_sample_counts_shrink_correctly():
    df = _panel()
    bt = rolling_origin_eval(df, ['fico_n'], [], first_test_year=2014)
    assert bt['train_n'].is_monotonic_increasing              # 窗口前进 train 变大
    assert (bt['test_n'] > 0).all()


def test_rolling_origin_raises_on_bad_window():
    df = _panel()
    with pytest.raises(ValueError):
        rolling_origin_eval(df, ['fico_n'], [], first_test_year=2030)
