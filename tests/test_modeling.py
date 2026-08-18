import numpy as np
import pandas as pd
import pytest

from src.modeling import LogisticClassifier, nll, sigmoid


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