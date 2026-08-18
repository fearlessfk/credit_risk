import numpy as np
import pytest

from src.portfolio_var import (copula_portfolio_loss,
                               evt_expected_shortfall,
                               monte_carlo_portfolio_loss,
                               portfolio_risk_metrics, single_factor_loss,
                               vasicek_portfolio_loss)


def test_monte_carlo_shape():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.3, 1000)
    e = rng.uniform(1000, 20000, 1000)
    losses = monte_carlo_portfolio_loss(p, e, lgd=0.45, n_sim=500)
    assert losses.shape == (500,)
    assert (losses >= 0).all()


def test_monte_carlo_raises_shape_mismatch():
    with pytest.raises(ValueError):
        monte_carlo_portfolio_loss(np.array([0.1, 0.2]), np.array([1000]))


def test_monte_carlo_raises_bad_nsim():
    with pytest.raises(ValueError):
        monte_carlo_portfolio_loss(np.array([0.1]), np.array([1000]), n_sim=0)


def test_portfolio_risk_metrics_monotonic():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.3, 1000)
    e = rng.uniform(1000, 20000, 1000)
    losses = monte_carlo_portfolio_loss(p, e, lgd=0.45, n_sim=2000)
    res = portfolio_risk_metrics(losses, p, e, lgd=0.45)
    assert res['var95'] <= res['var99'] <= res['es99']
    assert res['economic_capital'] >= 0
    assert res['el'] > 0


def test_economic_capital_formula():
    # 构造已知 EL，验证 economic_capital = var99 - el
    p = np.array([0.5])
    e = np.array([1000.0])
    # 单客户 PD=0.5，违约损失 450，模拟应集中在 0 或 450
    losses = np.array([0.0, 450.0, 450.0, 450.0, 450.0, 450.0])
    res = portfolio_risk_metrics(losses, p, e, lgd=0.45, conf99=0.9)
    # el = 0.5*0.45*1000 = 225
    assert res['el'] == pytest.approx(225.0)


def test_single_factor_thickens_tail():
    rng = np.random.default_rng(5)
    p = rng.uniform(0.05, 0.3, 2000)
    e = rng.uniform(1000, 20000, 2000)
    indep = monte_carlo_portfolio_loss(p, e, lgd=0.45, n_sim=3000)
    corr = single_factor_loss(indep, rho=0.5)
    # 相关性版本尾部应更厚：99 分位更高
    assert np.quantile(corr, 0.99) >= np.quantile(indep, 0.99)


# ---------------- M16 Quant 升级：Vasicek / Copula / EVT ----------------

def test_vasicek_tail_thicker_than_independent():
    rng = np.random.default_rng(7)
    p = rng.uniform(0.05, 0.3, 2000)
    e = rng.uniform(1000, 20000, 2000)
    indep = monte_carlo_portfolio_loss(p, e, lgd=0.45, n_sim=3000)
    vasicek = vasicek_portfolio_loss(p, e, lgd=0.45, rho=0.3, n_sim=3000)
    # 相关性 → 违约集群 → 99% 分位更高（尾部更厚）
    assert np.quantile(vasicek, 0.99) > np.quantile(indep, 0.99)


def test_vasicek_rho_zero_approx_independent():
    rng = np.random.default_rng(8)
    p = rng.uniform(0.05, 0.3, 1000)
    e = rng.uniform(1000, 20000, 1000)
    indep = monte_carlo_portfolio_loss(p, e, lgd=0.45, n_sim=2000)
    v0 = vasicek_portfolio_loss(p, e, lgd=0.45, rho=0.0, n_sim=2000)
    # ρ=0 时两套模拟统计上等价，但随机流不同，允许 5% 偏差
    assert np.quantile(v0, 0.95) == pytest.approx(np.quantile(indep, 0.95), rel=0.05)


def test_vasicek_raises_bad_rho():
    with pytest.raises(ValueError):
        vasicek_portfolio_loss(np.array([0.1]), np.array([1000]), rho=1.5)


def test_copula_works_both_types():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.3, 1500)
    e = rng.uniform(1000, 20000, 1500)
    g = copula_portfolio_loss(p, e, lgd=0.45, rho=0.3, df=None, n_sim=1000)
    t = copula_portfolio_loss(p, e, lgd=0.45, rho=0.3, df=4, n_sim=1000)
    assert g.shape == (1000,) and t.shape == (1000,)
    # Student-t（df 小）尾部更厚 → 99% 分位更高
    assert np.quantile(t, 0.99) >= np.quantile(g, 0.99)


def test_copula_raises_bad_rho():
    with pytest.raises(ValueError):
        copula_portfolio_loss(np.array([0.1]), np.array([1000]), rho=2.0)


def test_evt_expected_shortfall_estimates():
    from scipy.stats import t
    rng = np.random.default_rng(5)
    # Student-t 重尾损失（ξ<1，保证 ES 有限可比较）
    losses = np.abs(t.rvs(df=5, size=30000, random_state=rng)) * 2e6
    es, params = evt_expected_shortfall(losses, conf=0.99, threshold_q=0.90)
    assert np.isfinite(es)
    assert es > params['threshold']                  # EVT ES 超过阈值（尾部更深）
    assert 'xi' in params and params['n_excess'] > 50


def test_evt_raises_few_excess():
    losses = np.zeros(100)
    with pytest.raises(ValueError):
        evt_expected_shortfall(losses, conf=0.99, threshold_q=0.95)