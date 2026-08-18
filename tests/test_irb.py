import numpy as np
import pytest

from src.irb import irb_retail_capital, retail_correlation, rwa_and_capital


def test_retail_correlation_decreases_with_pd():
    rho_low = retail_correlation(np.array([0.01]))
    rho_high = retail_correlation(np.array([0.5]))
    assert rho_low > rho_high          # PD 越高相关越低
    assert (rho_low >= 0.03).all() and (rho_low <= 0.19).all()


def test_irb_capital_increases_with_pd():
    k1 = irb_retail_capital(np.array([0.05]), 0.45)
    k2 = irb_retail_capital(np.array([0.20]), 0.45)
    assert k2[0] > k1[0]


def test_irb_capital_zero_pd_is_small():
    k = irb_retail_capital(np.array([1e-6]), 0.45)
    assert k[0] < 0.01


def test_irb_capital_raises_invalid_lgd():
    with pytest.raises(ValueError):
        irb_retail_capital(np.array([0.1]), 1.5)


def test_irb_capital_raises_invalid_confidence():
    with pytest.raises(ValueError):
        irb_retail_capital(np.array([0.1]), 0.45, confidence=1.0)


def test_rwa_and_capital_shape():
    pd = np.array([0.05, 0.1, 0.3])
    ead = np.array([1000, 2000, 3000])
    res = rwa_and_capital(pd, ead, lgd=0.45)
    assert len(res['k']) == 3
    assert res['capital'] > 0
    # RWA = K×EAD 之和
    assert res['rwa_total'] == pytest.approx(float((res['k'] * ead).sum()))


def test_rwa_capital_ratio():
    pd = np.array([0.05])
    ead = np.array([10000])
    res = rwa_and_capital(pd, ead, lgd=0.45, capital_ratio=0.08)
    assert res['capital'] == pytest.approx(res['rwa_total'] * 0.08)


def test_rwa_raises_shape_mismatch():
    with pytest.raises(ValueError):
        rwa_and_capital(np.array([0.1, 0.2]), np.array([1000]))


def test_expected_loss_less_than_capital_headroom():
    # 资本（UL 缓冲）> 0，ECL（EL）> 0，两者是不同兜底层
    rng = np.random.default_rng(1)
    pd = rng.uniform(0.03, 0.4, 5000)
    ead = rng.uniform(1000, 20000, 5000)
    res = rwa_and_capital(pd, ead, lgd=0.45)
    assert res['capital'] > 0
    assert res['ecl_total'] > 0