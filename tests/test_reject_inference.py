import numpy as np
import pandas as pd
import pytest

from src.m9_advanced.reject_inference import (
    augment_approved_with_rejected,
    fit_base_model,
    fit_inferred_model,
    infer_rejected_labels,
)
from src.modeling import LogisticClassifier


def _make_data(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    z = -1.0 * x1 + 0.6 * x2
    p = 1 / (1 + np.exp(-z))
    y = (rng.uniform(0, 1, n) < p).astype(int)
    X = pd.DataFrame({'x1': x1, 'x2': x2})
    return X, y


def test_augment_approved_with_rejected_shape():
    X_app, y_app = _make_data(800)
    X_rej, _ = _make_data(200, seed=7)
    p_rej = np.full(len(X_rej), 0.3)

    X_aug, y_aug, w = augment_approved_with_rejected(X_app, y_app, X_rej, p_rej)
    assert len(X_aug) == 800 + 200 * 2          # 被拒样本复制两份
    assert len(y_aug) == len(w) == len(X_aug)
    assert list(X_aug.columns) == ['x1', 'x2']


def test_augment_weights_correct():
    X_app, y_app = _make_data(800)
    X_rej, _ = _make_data(200, seed=7)
    p_rej = np.full(len(X_rej), 0.3)

    X_aug, y_aug, w = augment_approved_with_rejected(X_app, y_app, X_rej, p_rej)
    # 批准样本权重全 1
    assert (w[:800] == 1.0).all()
    # 被拒复制两份：一份权重 p=0.3 标签1，一份权重 0.7 标签0
    assert np.allclose(w[800:1000], 0.3)
    assert np.allclose(w[1000:], 0.7)
    assert (y_aug[800:1000] == 1).all()
    assert (y_aug[1000:] == 0).all()


def test_augment_raises_on_feature_mismatch():
    X_app, y_app = _make_data(500)
    X_rej = pd.DataFrame({'only': np.zeros(50)})
    with pytest.raises(ValueError):
        augment_approved_with_rejected(X_app, y_app, X_rej, np.zeros(50))


def test_augment_empty_rejected_returns_approved():
    X_app, y_app = _make_data(500)
    X_rej = X_app.iloc[:0]
    X_aug, y_aug, w = augment_approved_with_rejected(X_app, y_app, X_rej, np.array([]))
    assert len(X_aug) == 500
    assert (w == 1.0).all()


def test_fit_base_model_returns_fitted_classifier():
    X_app, y_app = _make_data()
    m0 = fit_base_model(X_app, y_app)
    assert m0.beta().shape == (3,)
    assert np.isfinite(m0.beta()).all()


def test_infer_rejected_labels_in_range():
    X_app, y_app = _make_data(1500)
    X_rej, _ = _make_data(500, seed=9)
    m0 = fit_base_model(X_app, y_app)
    p = infer_rejected_labels(m0, X_rej)
    assert (p >= 0).all() and (p <= 1).all()
    assert len(p) == len(X_rej)


def test_fit_inferred_model_works():
    X_app, y_app = _make_data(1500)
    X_rej, _ = _make_data(500, seed=9)
    m0 = fit_base_model(X_app, y_app)
    p_rej = infer_rejected_labels(m0, X_rej)
    m1 = fit_inferred_model(X_app, y_app, X_rej, p_rej)
    assert np.isfinite(m1.beta()).all()
    assert m1.beta().shape == (3,)


def test_m1_detects_rejected_as_higher_risk():
    # 构造被拒人群特征明显高风险 -> 增强法后的模型应判定被拒人群违约率更高
    rng = np.random.default_rng(1)
    X_app, y_app = _make_data(2000)
    X_rej = pd.DataFrame({'x1': rng.normal(-2.5, 0.3, 1000),
                          'x2': rng.normal(0, 1, 1000)})
    m0 = fit_base_model(X_app, y_app)
    p_rej = infer_rejected_labels(m0, X_rej)
    m1 = fit_inferred_model(X_app, y_app, X_rej, p_rej)
    # 被拒人群预测违约率 > 批准集预测违约率（增强法保留了被拒人群的风险信号）
    assert m1.predict_proba(X_rej).mean() > m1.predict_proba(X_app).mean()
    # 且模型对全体人群的预测尺度高于仅批准模型
    assert np.concatenate([m1.predict_proba(X_app), m1.predict_proba(X_rej)]).mean() \
        > m0.predict_proba(X_app).mean()