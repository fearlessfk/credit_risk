import numpy as np
import pandas as pd
import pytest

from src.modeling import LogisticClassifier
from src.validation import (discrimination_report, hl_test, ks, ks_p_value,
                            psi)


def _make_data(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    z = -1.2 * x
    p = 1 / (1 + np.exp(-z))
    y = (rng.uniform(0, 1, n) < p).astype(int)
    X = pd.DataFrame({'x': x})
    m = n // 2
    return X.iloc[:m], y[:m], X.iloc[m:], y[m:]


def test_ks_perfect_separation():
    # 完美分开：分数能完全区分好坏 -> KS 接近 1
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.95])
    assert 0 <= ks(y, p) <= 1
    assert pytest.approx(ks(y, p), abs=1e-6) == 1.0


def test_ks_random_predictions_is_small():
    rng = np.random.default_rng(1)
    y = np.array([0] * 500 + [1] * 500)
    p = rng.uniform(0, 1, 1000)
    assert 0 <= ks(y, p) <= 0.5          # 随机打分 KS 也不会为负且较小


def test_ks_raises_on_mixed_shape():
    with pytest.raises(ValueError):
        ks(np.array([0, 1]), np.array([[0.1], [0.2]]))


def test_ks_raises_on_single_class():
    with pytest.raises(ValueError):
        ks(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3]))


def test_ks_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        ks(np.array([0, 1]), np.array([0.3]))


def test_discrimination_report_shape_and_range():
    X_tr, y_tr, X_ot, y_ot = _make_data()
    clf = LogisticClassifier().fit(X_tr, y_tr)
    report = discrimination_report(clf, X_tr, y_tr, X_ot, y_ot)

    assert list(report.columns) == ['data', 'KS', 'AUC']
    assert len(report) == 2
    assert list(report['data']) == ['train', 'OOT']
    assert (report['KS'] >= 0).all() and (report['KS'] <= 1).all()
    assert (report['AUC'] >= 0.5).all() and (report['AUC'] <= 1.0).all()


def test_discrimination_report_oot_only_predict():
    X_tr, y_tr, X_ot, y_ot = _make_data()
    # 训练只吃 train；对 OOT 打分不应改变任何训练参数
    before = LogisticClassifier().fit(X_tr, y_tr).beta()
    clf = LogisticClassifier().fit(X_tr, y_tr)
    discrimination_report(clf, X_tr, y_tr, X_ot, y_ot)
    assert clf.beta() == pytest.approx(before)


# ---------------- M8: 校准（H-L） ----------------

def test_hl_test_calibrated_data_passes():
    # 构造完美校准数据：p 就是真实生成概率 -> H-L 不显著
    rng = np.random.default_rng(7)
    n = 5000
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-1.0 * x)))
    y = (rng.uniform(0, 1, n) < p).astype(int)
    table, stat, pval = hl_test(y, p, n_bins=10)
    assert pval > 0.05          # 校准合格
    assert 'expected' in table.columns and 'actual_rate' in table.columns


def test_hl_test_miscalibrated_data_fails():
    # 构造严重偏离：预测概率整体夸大 -> H-L 显著
    rng = np.random.default_rng(7)
    n = 5000
    x = rng.normal(size=n)
    true_p = 1 / (1 + np.exp(-(-1.0 * x)))
    y = (rng.uniform(0, 1, n) < true_p).astype(int)
    biased_p = np.clip(true_p * 2.0, 0.01, 0.99)   # 概率翻倍 -> 明显高估
    _, stat, pval = hl_test(y, biased_p, n_bins=10)
    assert pval < 0.05          # 校准显著偏离


def test_hl_test_raises_on_shape_mismatch():
    with pytest.raises(ValueError):
        hl_test(np.array([0, 1]), np.array([0.1, 0.2, 0.3]))


# ---------------- M8: 稳定性（PSI） ----------------

def test_psi_identical_distribution_is_zero():
    rng = np.random.default_rng(3)
    scores = rng.normal(size=5000)
    assert psi(scores, scores) == pytest.approx(0.0, abs=1e-8)


def test_psi_small_shift_positive():
    rng = np.random.default_rng(3)
    base = rng.normal(size=5000)
    shifted = base + 0.1
    assert psi(base, shifted) > 0


def test_psi_big_shift_is_larger_than_small():
    rng = np.random.default_rng(3)
    base = rng.normal(size=5000)
    small = psi(base, base + 0.1)
    large = psi(base, base + 1.5)
    assert large > small


def test_psi_monotonic_transform_invariant():
    # 分数与概率是单调变换，PSI 应一致
    rng = np.random.default_rng(5)
    base_p = rng.uniform(0.05, 0.5, 5000)
    oot_p = base_p * 1.2
    psi_p = psi(base_p, oot_p)
    base_s = -np.log(base_p)      # 严格单调递减变换
    oot_s = -np.log(oot_p)
    assert psi_p == pytest.approx(psi(base_s, oot_s), abs=1e-4)


# ---------------- M7 Quant 升级：KS 渐近 p 值 ----------------

def test_ks_p_value_perfect_separation_significant():
    # 完美分开 -> KS≈1 -> p 极小（显著）
    y = np.array([0] * 100 + [1] * 100)
    p = np.array([0.1] * 100 + [0.9] * 100)
    assert ks_p_value(y, p) < 0.05


def test_ks_p_value_random_not_significant():
    # 随机打分 -> p 大（不显著）
    rng = np.random.default_rng(1)
    y = np.array([0] * 500 + [1] * 500)
    p = rng.uniform(0, 1, 1000)
    assert ks_p_value(y, p) > 0.05


def test_ks_p_value_in_0_1():
    df = _make_data()[0]
    y = np.array([0] * 1000 + [1] * 1000)
    p = np.linspace(0, 1, 2000)
    assert 0 <= ks_p_value(y, p) <= 1


def test_ks_p_value_raises_single_class():
    with pytest.raises(ValueError):
        ks_p_value(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3]))