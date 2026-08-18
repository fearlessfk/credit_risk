import numpy as np
import pandas as pd
import pytest

from src.scorecard import Scorecard, classify_scores, cutoff_curve, score_band_table


def _make_scores(n=5000, seed=1):
    rng = np.random.default_rng(seed)
    s = rng.normal(600, 60, n)
    p_bad = 1 / (1 + np.exp(-(700 - s) / 40))   # 分越低越危险
    y = (rng.uniform(0, 1, n) < p_bad).astype(int)
    return s, y


def test_score_band_table_structure():
    s, y = _make_scores()
    tbl = score_band_table(s, y)
    assert list(tbl.columns) == ['band', 'n', 'bad_rate', 'cum_pass_rate', 'cum_bad_rate']
    assert len(tbl) > 0
    # 累计通过率首行为 1.0（最低档及以上 = 全部）
    assert tbl.iloc[0]['cum_pass_rate'] == pytest.approx(1.0, abs=0.01)


def test_score_band_table_bad_rate_decreases_with_higher_bands():
    s, y = _make_scores()
    tbl = score_band_table(s, y)
    # 更高分数段违约率更低（单调性）
    rates = tbl['bad_rate'].to_numpy()
    assert rates[-1] < rates[0]


def test_score_band_table_raises_length_mismatch():
    with pytest.raises(ValueError):
        score_band_table(np.array([1, 2]), np.array([0]))


def test_cutoff_curve_monotonic():
    s, y = _make_scores()
    curve = cutoff_curve(s, y, thresholds=[520, 560, 600, 640])
    # cutoff 上移 → 通过率下降、坏账率下降
    assert (curve['pass_rate'].diff().dropna() < 0).all()
    assert (curve['bad_rate'].diff().dropna() < 0).all()


def test_classify_scores_three_tiers():
    s = np.array([480, 550, 620])
    out = classify_scores(s, reject_cut=530, accept_cut=570)
    assert list(out) == ['Reject', 'Review', 'Accept']


def test_classify_scores_boundaries():
    # 恰好等于 cutoff 的边界值
    s = np.array([530, 570])
    out = classify_scores(s, reject_cut=530, accept_cut=570)
    assert list(out) == ['Review', 'Accept']


def test_classify_scores_invalid_cutoffs():
    with pytest.raises(ValueError):
        classify_scores(np.array([1]), reject_cut=600, accept_cut=500)


def test_classify_scores_tier_stats_on_real_shape():
    s, y = _make_scores()
    tiers = classify_scores(s, reject_cut=540, accept_cut=620)
    df = pd.DataFrame({'tier': tiers, 'y': y})
    accept_bad = df.loc[df['tier'] == 'Accept', 'y'].mean()
    reject_bad = df.loc[df['tier'] == 'Reject', 'y'].mean()
    assert accept_bad < reject_bad            # Accept 档违约率最低