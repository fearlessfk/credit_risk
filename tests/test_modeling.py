import numpy as np
import pandas as pd
import pytest

from src.modeling import LogisticClassifier, nll, recalibrate_intercept, sigmoid


def _make_logistic_df(n: int = 2000) -> pd.DataFrame:
    """构造"特征越高违约越少"的数据，MLE 可稳定收敛。"""
    rng = np.random.default_rng(42)
    x = rng.uniform(-2, 2, n)
    z = -0.8 * x
    p = 1 / (1 + np.exp(-z))
    y = (rng.uniform(0, 1, n) < p).astype(int)
    return pd.DataFrame({'x': x, 'y': y})


def test_sigmoid_basic_values():
    assert sigmoid(0) == pytest.approx(0.5)
    assert sigmoid(2) == pytest.approx(0.881, abs=1e-3)
    assert sigmoid(-2) == pytest.approx(0.119, abs=1e-3)


def test_sigmoid_bounds_and_vectorization():
    z = np.linspace(-10, 10, 101)
    out = sigmoid(z)
    assert (out > 0).all() and (out < 1).all()
    assert out.shape == z.shape


def test_fit_reduces_nll():
    df = _make_logistic_df()
    X, y = df[['x']], df['y']
    clf = LogisticClassifier().fit(X, y)
    p = clf.predict_proba(X)
    assert nll(y, p) < nll(y, np.full(len(y), y.mean()))


def test_mle_beta_sign_matches_data_generating():
    df = _make_logistic_df()
    clf = LogisticClassifier().fit(df[['x']], df['y'])
    assert clf.beta().shape == (2,)               # [intercept, beta_x]
    assert clf.beta()[1] < 0                      # x 越高违约越少 -> 系数为负


def test_log_odds_and_beta_consistency():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 2)).astype(float)
    y = (rng.uniform(0, 1, 200) < 0.3).astype(int)
    clf = LogisticClassifier().fit(X, y)
    beta = clf.beta()
    manual = beta[0] + X @ beta[1:]
    assert clf.log_odds(X) == pytest.approx(manual)
    assert clf.predict_proba(X) == pytest.approx(sigmoid(manual))


def test_predict_proba_in_range():
    df = _make_logistic_df()
    clf = LogisticClassifier().fit(df[['x']], df['y'])
    p = clf.predict_proba(df[['x']])
    assert (p >= 0).all() and (p <= 1).all()


def test_predict_respects_threshold():
    df = _make_logistic_df()
    clf = LogisticClassifier().fit(df[['x']], df['y'])
    pred = clf.predict(df[['x']], threshold=0.5)
    assert set(np.unique(pred)).issubset({0, 1})


def test_fit_raises_on_nan_feature():
    df = _make_logistic_df()
    X = df[['x']].copy()
    X.loc[0, 'x'] = np.nan
    with pytest.raises(ValueError):
        LogisticClassifier().fit(X, df['y'])


def test_fit_raises_on_inf_feature():
    df = _make_logistic_df()
    X = df[['x']].copy()
    X.loc[0, 'x'] = np.inf
    with pytest.raises(ValueError):
        LogisticClassifier().fit(X, df['y'])


def test_fit_raises_on_non_binary_y():
    df = _make_logistic_df()
    with pytest.raises(ValueError):
        LogisticClassifier().fit(df[['x']], df['y'].replace({1: 2}))


def test_fit_raises_on_length_mismatch():
    df = _make_logistic_df()
    with pytest.raises(ValueError):
        LogisticClassifier().fit(df[['x']], df['y'].iloc[:-1])


def test_predict_proba_before_fit_raises():
    with pytest.raises(RuntimeError):
        LogisticClassifier().predict_proba(np.zeros((3, 1)))


def test_feature_names_kept_from_dataframe():
    df = _make_logistic_df()
    X = df[['x']].rename(columns={'x': 'fico_woe'})
    clf = LogisticClassifier().fit(X, df['y'])
    assert clf.feature_names_ == ['fico_woe']


def test_nll_helper():
    y = np.array([1.0, 0.0, 1.0])
    p = np.array([0.9, 0.8, 0.7])
    assert nll(y, p) == pytest.approx(-np.mean([np.log(0.9), np.log(0.2), np.log(0.7)]))


# ---------------- M8 闭环: recalibration（截距平移） ----------------

def _biased_model(n=4000, seed=7):
    """拟合后人为压低截距 1.0，模拟 population drift 造成的系统性低估。"""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({'x1': rng.normal(size=n), 'x2': rng.normal(size=n)})
    z = -1.0 * X['x1'] + 0.5 * X['x2']
    p = 1 / (1 + np.exp(-z))
    y = (rng.uniform(0, 1, n) < p).astype(int)
    clf = LogisticClassifier().fit(X, y)
    clf.model_.intercept_[0] -= 1.0            # 注入偏差
    return clf, X, y


def test_recalibrate_aligns_mean_prediction():
    clf, X, y = _biased_model()
    info = recalibrate_intercept(clf, X, y)
    # 不动点迭代后均值概率应精确对齐（sigmoid 非线性已被迭代吸收）
    assert info['pred_after'] == pytest.approx(info['actual_rate'], abs=1e-3)
    assert abs(info['pred_after'] - info['actual_rate']) < \
        abs(info['pred_before'] - info['actual_rate'])


def test_recalibrate_preserves_ranking_ks_invariant():
    # 截距平移是严格单调变换：KS 必须逐位不变
    from src.validation import ks as ks_fn
    clf, X, y = _biased_model()
    ks_before = ks_fn(y, clf.predict_proba(X))
    recalibrate_intercept(clf, X, y)
    ks_after = ks_fn(y, clf.predict_proba(X))
    assert ks_after == pytest.approx(ks_before, abs=1e-12)


def test_recalibrate_moves_gap_in_right_direction():
    clf, X, y = _biased_model()
    info = recalibrate_intercept(clf, X, y)
    assert info['gap_logit'] > 0               # 低估 -> 截距上调
    assert info['pred_after'] > info['pred_before']


def test_recalibrate_before_fit_raises():
    with pytest.raises(RuntimeError):
        recalibrate_intercept(LogisticClassifier(), np.zeros((3, 1)), np.array([0, 1, 0]))