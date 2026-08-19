import numpy as np
import pandas as pd
import pytest

from src.master_scale import (assign_grades, build_master_scale,
                              grade_default_rate_by_year, grade_mix_by_year)


def _make_scored(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    s = rng.normal(600, 60, n)
    p = 1 / (1 + np.exp((s - 600) / 40))
    y = (rng.uniform(0, 1, n) < p).astype(int)
    return s, p, y


def test_master_scale_structure_and_ordering():
    s, p, y = _make_scored()
    ms = build_master_scale(s, p, y, n_grades=10)
    assert len(ms) == 10
    assert list(ms.index) == list(range(1, 11))            # 1=最好
    # 等级越差（数字大），分数越低、PD 越高、违约率越高（单调）
    assert ms['score_hi'].is_monotonic_decreasing
    assert ms['mean_pd'].is_monotonic_increasing
    assert ms['bad_rate'].is_monotonic_increasing
    assert ms['pct'].sum() == pytest.approx(1.0, abs=0.01) # 等频：每级约10%


def test_master_scale_calib_ratio_direction():
    # 模型 PD 系统性低估 2 倍 -> calib_ratio ≈ 2
    s, p, y = _make_scored()
    ms = build_master_scale(s, p / 2.0, y, n_grades=8)
    assert (ms['calib_ratio'].dropna() > 1.5).all()


def test_assign_grades_roundtrip():
    s, p, y = _make_scored()
    ms = build_master_scale(s, p, y, n_grades=10)
    g = assign_grades(s, ms)
    assert set(np.unique(g)).issubset(set(ms.index))
    # 分数最低的样本应落在最差等级（数字最大）
    assert g[np.argmin(s)] == ms.index.max()
    assert g[np.argmax(s)] == ms.index.min()


def test_assign_grades_out_of_range_clips():
    s, p, y = _make_scored(n=2000)
    ms = build_master_scale(s, p, y, n_grades=5)
    extreme = np.array([s.min() - 500, s.max() + 500])
    g = assign_grades(extreme, ms)
    assert g[0] == ms.index.max() and g[1] == ms.index.min()


def test_grade_mix_by_year_shape():
    s, p, y = _make_scored(n=3000)
    ms = build_master_scale(s, p, n_grades=5)
    g = assign_grades(s, ms)
    df = pd.DataFrame({
        'issue_d': pd.date_range('2014-01-01', periods=len(s), freq='D'),
    })
    mix = grade_mix_by_year(df, g)
    assert mix.index.min() == 2014
    # 每行的等级占比合计 = 100%
    assert np.allclose(mix.sum(axis=1), 100.0, atol=0.5)


def test_grade_default_rate_monotone_within_year():
    s, p, y = _make_scored(n=5000)
    ms = build_master_scale(s, p, n_grades=6)
    g = assign_grades(s, ms)
    df = pd.DataFrame({
        'issue_d': pd.date_range('2015-01-01', periods=len(s), freq='D'),
        'Default': y,
    })
    t = grade_default_rate_by_year(df, g, min_n=50)
    # 任一年份内：等级越差违约率总体越高。相邻小等级允许抽样噪声，
    # 断言用 Spearman 秩相关（监管常用的"等级-违约率一致性"检验）
    from scipy.stats import spearmanr
    for col in t.columns:
        vals = t[col].dropna()
        if len(vals) > 2:
            rho, _ = spearmanr(vals.index.to_numpy(), vals.to_numpy())
            assert rho > 0.8


def test_build_raises_on_shape_mismatch():
    with pytest.raises(ValueError):
        build_master_scale(np.zeros(10), np.zeros(5), n_grades=3)
    with pytest.raises(ValueError):
        build_master_scale(np.zeros(10), np.zeros(10), n_grades=1)
