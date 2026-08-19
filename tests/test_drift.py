import numpy as np
import pandas as pd
import pytest

from src.drift import adversarial_validation


def _two_period(n=2000, drift_col=None, shift=2.0, seed=42):
    """构造 train/OOT 两期特征；drift_col 指定的列加均值漂移。"""
    rng = np.random.default_rng(seed)
    cols = ['a', 'b', 'c']
    X_tr = pd.DataFrame({c: rng.normal(size=n) for c in cols})
    X_ot = pd.DataFrame({c: rng.normal(size=n) for c in cols})
    if drift_col:
        X_ot[drift_col] += shift
    return X_tr, X_ot


def test_no_drift_auc_near_half():
    X_tr, X_ot = _two_period()
    res = adversarial_validation(X_tr, X_ot)
    assert res['auc'] < 0.60
    assert '无实质差异' in res['verdict']


def test_drifted_column_is_top_importance():
    X_tr, X_ot = _two_period(drift_col='b', shift=3.0)
    res = adversarial_validation(X_tr, X_ot)
    assert res['auc'] > 0.7
    assert res['importance'].index[0] == 'b'          # 漂的是 b，归因到 b
    assert '漂移' in res['verdict']


def test_importance_sorted_desc():
    X_tr, X_ot = _two_period(drift_col='c', shift=2.5)
    imp = adversarial_validation(X_tr, X_ot)['importance']
    assert imp.is_monotonic_decreasing


def test_column_mismatch_raises():
    X_tr, X_ot = _two_period()
    X_ot = X_ot.rename(columns={'a': 'x'})
    with pytest.raises(ValueError):
        adversarial_validation(X_tr, X_ot)
