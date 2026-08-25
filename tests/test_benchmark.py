import numpy as np
import pandas as pd
import pytest

from src.benchmark import BenchmarkModels
from src.modeling import LogisticClassifier


def _make_benchmark_data(n: int = 3000, seed: int = 42) -> tuple:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    z = -0.9 * x1 - 0.3 * x2 + 0.2 * x1 * x2   # 含交互项，XGB 应略占优
    p = 1 / (1 + np.exp(-z))
    y = (rng.uniform(0, 1, n) < p).astype(int)
    X = pd.DataFrame({'a': x1, 'b': x2})
    m = n // 2
    return X.iloc[:m], y[:m], X.iloc[m:], y[m:]


def test_make_xgboost_defaults_builds_model():
    m = BenchmarkModels.make_xgboost()
    assert isinstance(m, object)


def test_make_lightgbm_challenger():
    m = BenchmarkModels.make_lightgbm(n_estimators=30)
    X_tr, y_tr, X_ot, y_ot = _make_benchmark_data(n=2000)
    m.fit(X_tr, y_tr)
    assert m.predict_proba(X_ot).shape[0] == len(X_ot)


def test_make_catboost_challenger():
    m = BenchmarkModels.make_catboost(n_estimators=30)
    X_tr, y_tr, X_ot, y_ot = _make_benchmark_data(n=2000)
    m.fit(X_tr, y_tr)
    assert m.predict_proba(X_ot).shape[0] == len(X_ot)


def test_multi_challenger_auc_table():
    X_tr, y_tr, X_ot, y_ot = _make_benchmark_data(n=4000)
    bench = BenchmarkModels({
        'Logistic': LogisticClassifier(),
        'XGBoost': BenchmarkModels.make_xgboost(n_estimators=50, max_depth=2),
        'LightGBM': BenchmarkModels.make_lightgbm(n_estimators=50),
    }).fit_on(X_tr, y_tr)
    table = bench.auc_table(X_tr, y_tr, X_ot, y_ot)
    assert len(table) == 3
    assert (table['oot_AUC'] > 0.5).all()


def test_auc_table_returns_expected_shape_and_range():
    X_tr, y_tr, X_ot, y_ot = _make_benchmark_data()
    logit = LogisticClassifier()
    bench = BenchmarkModels({
        'Logistic': logit,
        'XGBoost': BenchmarkModels.make_xgboost(n_estimators=50, max_depth=2),
    }).fit_on(X_tr, y_tr)

    table = bench.auc_table(X_tr, y_tr, X_ot, y_ot)
    assert list(table.columns) == ['model', 'train_AUC', 'oot_AUC']
    assert len(table) == 2
    assert (table['oot_AUC'] > 0.5).all()          # 两个模型都优于瞎猜
    assert (table['oot_AUC'] < 1.0).all()


def test_auc_table_after_fit_returns_valid_rows():
    # 修复记录 2026-08-18：原名暗示测"未 fit"，实际测的是 fit 后对比表一致性——改名求实
    X_tr, y_tr, X_ot, y_ot = _make_benchmark_data()
    # 未 fit 的模型 predict_proba 前会怎样交给模型自身；这里确保对比表不因列数炸掉
    bench = BenchmarkModels({
        'Logistic': LogisticClassifier(),
        'XGBoost': BenchmarkModels.make_xgboost(n_estimators=50, max_depth=2),
    }).fit_on(X_tr, y_tr)
    table = bench.auc_table(X_tr, y_tr, X_ot, y_ot)
    assert table.oot_AUC.iloc[0] > 0.5


def test_recommend_says_scorecard_when_gap_small():
    table = pd.DataFrame({
        'model': ['Logistic', 'XGBoost'],
        'train_AUC': [0.65, 0.70],
        'oot_AUC': [0.60, 0.603],
    })
    assert '评分卡够用' in BenchmarkModels({'x': None}).recommend(table)


def test_recommend_warns_when_gap_large():
    table = pd.DataFrame({
        'model': ['Logistic', 'XGBoost'],
        'train_AUC': [0.65, 0.95],
        'oot_AUC': [0.60, 0.70],
    })
    assert '警惕复杂度' in BenchmarkModels({'x': None}).recommend(table)


def test_recommend_rejects_single_model():
    table = pd.DataFrame({'model': ['Logistic'], 'train_AUC': [0.65], 'oot_AUC': [0.60]})
    assert '至少需要两个' in BenchmarkModels({'x': None}).recommend(table)


def test_benchmark_requires_models():
    with pytest.raises(ValueError):
        BenchmarkModels({})