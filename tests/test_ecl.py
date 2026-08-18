import numpy as np
import pandas as pd
import pytest

from src.ecl import (assign_stage, attribute_ecl, concentration_share,
                     ecl_per_loan, ecl_with_stage, lgd_beta_params,
                     lgd_beta_samples, pd_term_structure, portfolio_ecl)


def test_ecl_per_loan_basic():
    p = np.array([0.2, 0.5])
    e = np.array([1000, 2000])
    out = ecl_per_loan(p, e, lgd=0.5)
    assert np.allclose(out, [0.2 * 0.5 * 1000, 0.5 * 0.5 * 2000])


def test_ecl_per_loan_raises_shape_mismatch():
    with pytest.raises(ValueError):
        ecl_per_loan(np.array([0.1, 0.2]), np.array([1000]))


def test_ecl_per_loan_raises_invalid_lgd():
    with pytest.raises(ValueError):
        ecl_per_loan(np.array([0.1]), np.array([1000]), lgd=1.5)


def test_ecl_zero_when_pd_zero():
    out = ecl_per_loan(np.array([0.0]), np.array([5000]), lgd=0.45)
    assert out[0] == 0.0


def test_portfolio_ecl_ratio():
    p = np.array([0.1, 0.1])
    e = np.array([1000, 3000])
    res = portfolio_ecl(p, e, lgd=0.5)
    assert res['ecl_total'] == pytest.approx(0.1 * 0.5 * 4000)
    assert res['ecl_ratio'] == pytest.approx(0.1 * 0.5)
    assert len(res['ecl_per_loan']) == 2


def test_assign_stage_thresholds():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.6, 10000)
    stage = assign_stage(p)
    assert set(np.unique(stage)).issubset({1, 2, 3})
    # 更高的 PD 一定有更高的 stage（单调）
    assert stage[p < 0.1].max() <= stage[p > 0.5].min()


def test_ecl_with_stage_stage3_not_less_than_stage1():
    # 高 PD（Stage3）的单笔 ECL 应显著高于低 PD（Stage1）
    p = np.array([0.05, 0.3, 0.6])   # 理论 Stage1/2/3（若 q1/q2 取中位阈值）
    e = np.array([1000, 1000, 1000])
    ecl, stage, tbl = ecl_with_stage(p, e, lgd=0.5, tenor_stage2=2.0)
    assert stage[0] <= stage[1] <= stage[2]
    assert ecl[2] > ecl[0]
    assert 'count' in tbl.columns and 'sum' in tbl.columns


def test_ecl_with_stage_total_positive():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.6, 5000)
    e = rng.uniform(1000, 30000, 5000)
    ecl, stage, tbl = ecl_with_stage(p, e, lgd=0.45)
    assert ecl.sum() > 0
    assert set(np.unique(stage)).issubset({1, 2, 3})


# ---------------- M12: ECL 归因 ----------------

def _make_attribution_data(n=1000, seed=5):
    rng = np.random.default_rng(seed)
    loans = pd.DataFrame({
        'purpose': rng.choice(['A', 'B', 'C'], size=n, p=[0.5, 0.3, 0.2]),
        'fico_seg': rng.choice(['low', 'high'], size=n, p=[0.4, 0.6]),
        'loan_amnt': rng.uniform(1000, 20000, n),
    })
    ecl = rng.uniform(0, 2000, n)
    return loans, ecl


def test_attribute_ecl_structure():
    loans, ecl = _make_attribution_data()
    g = attribute_ecl(loans, ecl, 'purpose')
    assert list(g.columns) == ['n', 'ecl', 'exp', 'ecl_share', 'exp_share', 'ecl_per_cust']
    assert g['ecl_share'].sum() == pytest.approx(100.0, abs=0.1)
    assert len(g) == 3


def test_attribute_ecl_sorted_by_ecl_desc():
    loans, ecl = _make_attribution_data()
    g = attribute_ecl(loans, ecl, 'purpose')
    assert g['ecl'].is_monotonic_decreasing


def test_attribute_ecl_raises_length_mismatch():
    loans, _ = _make_attribution_data(500)
    with pytest.raises(ValueError):
        attribute_ecl(loans, np.zeros(10), 'purpose')


def test_attribute_ecl_raises_missing_feature():
    loans, ecl = _make_attribution_data(500)
    with pytest.raises(ValueError):
        attribute_ecl(loans, ecl, 'not_there')


def test_concentration_share():
    loans, ecl = _make_attribution_data()
    g = attribute_ecl(loans, ecl, 'purpose')
    c = concentration_share(g, top_k=2)
    assert c['n_groups'] == 3
    assert 0 <= c['top_share'] <= 100
    assert len(c['top_groups']) == 2


def test_concentration_share_requires_ecl_share():
    with pytest.raises(ValueError):
        concentration_share(pd.DataFrame({'x': [1, 2]}))


# ---------------- M11 Quant 升级：Markov 链 PD ----------------

def test_pd_term_structure_monotonic_increasing():
    cum = pd_term_structure(0.05, horizon=5)
    assert (np.diff(cum) >= 0).all()      # 累计违约概率单调上升
    assert cum[-1] > cum[0]


def test_pd_term_structure_bounds():
    cum = pd_term_structure(0.10, horizon=10)
    assert (cum >= 0).all() and (cum <= 1).all()
    assert cum[0] < 0.30                  # 首年违约不应过大


def test_pd_term_structure_raises_bad_pd():
    with pytest.raises(ValueError):
        pd_term_structure(1.5, horizon=3)


# ---------------- M11 Quant 升级：Beta LGD ----------------

def test_lgd_beta_params_matches_moments():
    alpha, beta = lgd_beta_params(0.45, 0.2)
    mean = alpha / (alpha + beta)
    var = alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1))
    assert mean == pytest.approx(0.45, abs=1e-6)
    assert np.sqrt(var) == pytest.approx(0.2, abs=1e-6)


def test_lgd_beta_samples_in_0_1():
    samples = lgd_beta_samples(0.45, 0.2, n=10000, seed=42)
    assert (samples >= 0).all() and (samples <= 1).all()
    assert samples.mean() == pytest.approx(0.45, abs=0.01)


def test_lgd_beta_params_raises_bad_std():
    with pytest.raises(ValueError):
        lgd_beta_params(0.45, 1.0)        # 标准差太大不合法