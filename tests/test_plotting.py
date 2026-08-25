import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import WOEBinner
from src.master_scale import build_master_scale
from src.plotting import plot_master_scale, plot_rolling_backtest, plot_woe, save_fig


def _fitted_binner(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    fico = rng.uniform(600, 850, n)
    p = 0.8 - (fico - 600) / 250 * 0.6
    y = (rng.uniform(0, 1, n) < p).astype(int)
    df = pd.DataFrame({'fico_n': fico, 'Default': y})
    return WOEBinner(q=5).fit(df, 'fico_n')


def test_plot_woe_returns_axes(tmp_path):
    b = _fitted_binner()
    ax = plot_woe(b, feature_label='FICO')
    assert ax is not None
    out = save_fig(ax, tmp_path / 'woe.png')
    import os
    assert os.path.exists(out) and os.path.getsize(out) > 1000


def test_plot_woe_before_fit_raises():
    with pytest.raises(RuntimeError):
        plot_woe(WOEBinner())


def test_plot_master_scale(tmp_path):
    rng = np.random.default_rng(1)
    n = 4000
    s = rng.normal(600, 60, n)
    p = 1 / (1 + np.exp((s - 600) / 40))
    y = (rng.uniform(0, 1, n) < p).astype(int)
    ms = build_master_scale(s, p, y, n_grades=8)
    ax = plot_master_scale(ms)
    assert ax is not None
    save_fig(ax, tmp_path / 'ms.png')


def test_plot_rolling_backtest(tmp_path):
    bt = pd.DataFrame({
        'test_year': [2015, 2016, 2017, 2018],
        'ks': [0.20, 0.22, 0.23, 0.21],
        'auc': [0.64, 0.65, 0.66, 0.65],
        'gap': [0.01, 0.03, 0.05, 0.06],
    })
    ax = plot_rolling_backtest(bt)
    assert ax is not None
    save_fig(ax, tmp_path / 'bt.png')
