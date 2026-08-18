import numpy as np
import pandas as pd
import pytest

from src.scorecard import Scorecard

# 与 M5.4 教学一致的真实系数量级（从手写 Logistic 收敛结果近似）。
BETA = np.array([-1.45, -0.19, -0.42, -0.27, -0.58])
FEATS = ['revenue', 'dti_n', 'loan_amnt', 'fico_n']


def test_band_a_default_parameters():
    s = Scorecard()
    assert s.B == pytest.approx(20 / np.log(2), abs=1e-10)
    assert s.A == pytest.approx(600 - s.B * np.log(50), abs=1e-10)


def test_reference_odds_maps_exactly_to_base_score():
    # 回归测试：A 的符号。Good/Bad = base_odds 时分数必须恰为 base_score。
    s = Scorecard(base_score=600, base_odds=50, pdo=20).fit([0.0, 1.0], ['f'])
    z_ref = -np.log(50)                 # z = ln(Bad/Good) = ln(1/50)
    score = s.score(np.array([[z_ref]]))
    assert score[0] == pytest.approx(600, abs=1e-9)


def test_doubled_odds_adds_exactly_pdo():
    s = Scorecard(base_score=600, base_odds=50, pdo=20).fit([0.0, 1.0], ['f'])
    x_good = -np.log(50)                # Good/Bad = 50
    x_better = -np.log(100)             # Good/Bad = 100，odds 翻倍
    scores = s.score(np.array([[x_good], [x_better]]))
    assert scores[1] - scores[0] == pytest.approx(20, abs=1e-9)


def test_pdo_doubles_b():
    assert Scorecard(pdo=40).B == pytest.approx(2 * Scorecard(pdo=20).B)


def test_fit_exposes_betas():
    s = Scorecard().fit(BETA, FEATS)
    assert s.intercept_ == pytest.approx(BETA[0])
    assert list(s.feature_names_) == FEATS
    assert s.betas_ == pytest.approx(BETA[1:])


def test_fit_validates_beta_length():
    with pytest.raises(ValueError):
        Scorecard().fit(BETA[:-1], FEATS)      # 少一个截距/系数


def test_score_before_fit_raises():
    with pytest.raises(RuntimeError):
        Scorecard().score(np.zeros((3, 4)))


def test_log_odds_matches_manual():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 4))
    s = Scorecard().fit(BETA, FEATS)
    manual = BETA[0] + X @ BETA[1:]
    assert s.log_odds(X) == pytest.approx(manual)


def test_score_negative_correlation_with_prob():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 4))
    s = Scorecard().fit(BETA, FEATS)

    z = s.log_odds(X)
    p_bad = 1 / (1 + np.exp(-z))
    score = s.score(X)

    assert score.shape == (500,)
    corr = float(np.corrcoef(score, p_bad)[0, 1])
    assert corr < -0.9          # 风险越高，分数越低


def test_dataframe_column_order_mismatch_raises():
    # 同名列不同顺序一定会被强校验拦截，防止系数套错列。
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(20, 4)), columns=FEATS)
    s = Scorecard().fit(BETA, FEATS)
    with pytest.raises(ValueError):
        s.score(X[list(reversed(FEATS))])


def test_dataframe_unexpected_column_raises():
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(20, 5)), columns=FEATS + ['extra'])
    s = Scorecard().fit(BETA, FEATS)
    with pytest.raises(ValueError):
        s.log_odds(X)


def test_score_components_preserves_dataframe_index():
    rng = np.random.default_rng(7)
    idx = pd.Index([1001, 1002, 1003, 1004, 1005])
    X = pd.DataFrame(rng.normal(size=(5, 4)), index=idx, columns=FEATS)
    s = Scorecard().fit(BETA, FEATS)
    comp = s.score_components(X)
    assert list(comp.index) == list(idx)       # 原始索引不擦除，可回联到客户
    assert np.allclose(comp['total'].to_numpy(), s.score(X), atol=1e-9)


def test_components_sum_equals_total_score():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 4))
    s = Scorecard().fit(BETA, FEATS)

    comp = s.score_components(X)
    assert list(comp.index) == list(range(100))
    assert list(comp.columns) == FEATS + ['intercept', 'total']

    assert np.allclose(comp['total'].to_numpy(), s.score(X), atol=1e-9)
    assert comp['intercept'].nunique() == 1       # 截距分全员相同


def test_score_components_validate_column_count():
    s = Scorecard().fit(BETA, FEATS)
    with pytest.raises(ValueError):
        s.score_components(np.zeros((5, 3)))