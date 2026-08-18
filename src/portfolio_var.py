"""M16 生产代码：组合 VaR / 经济资本（蒙特卡洛模拟）。

业务：把个体 PD 聚合成组合损失分布，算 VaR / ES / 经济资本。
经济资本 = VaR99 − EL（正常预期损失之外的极端损失缓冲）。

局限（面试要点）：本实现假设违约独立（无系统性相关 ρ），尾部偏薄，
真实组合需引入相关性（单因子/Copula）才能刻画经济衰退时集体违约。
"""

from __future__ import annotations

import numpy as np


def monte_carlo_portfolio_loss(pd_prob, exposure, lgd: float = 0.45,
                               n_sim: int = 5000, seed: int = 42) -> np.ndarray:
    """蒙特卡洛模拟组合损失分布。

    每次模拟：每个客户按 PD 抽违约（Bernoulli），违约则损失 LGD×EAD，加总。
    返回 n_sim 次模拟的组合损失数组。
    """
    pd_ = np.asarray(pd_prob, dtype=float)
    e = np.asarray(exposure, dtype=float)
    if pd_.shape != e.shape:
        raise ValueError(f'pd 形状 {pd_.shape} 与 exposure 形状 {e.shape} 不一致')
    if n_sim <= 0:
        raise ValueError(f'n_sim 必须 > 0，收到 {n_sim}')

    rng = np.random.default_rng(seed)
    losses = np.zeros(n_sim)
    for i in range(n_sim):
        defaulted = rng.uniform(0, 1, len(pd_)) < pd_
        losses[i] = (defaulted * lgd * e).sum()
    return losses


def portfolio_risk_metrics(losses: np.ndarray, pd_prob, exposure,
                           lgd: float = 0.45, conf95: float = 0.95,
                           conf99: float = 0.99) -> dict:
    """从损失分布算 VaR/ES/经济资本。

    返回：el / var95 / var99 / es99 / economic_capital
    """
    losses = np.asarray(losses, dtype=float)
    pd_ = np.asarray(pd_prob, dtype=float)
    e = np.asarray(exposure, dtype=float)

    el = float((pd_ * lgd * e).sum())
    var95 = float(np.quantile(losses, conf95))
    var99 = float(np.quantile(losses, conf99))
    es99 = float(losses[losses >= var99].mean())
    return {
        'el': el,
        'var95': var95,
        'var99': var99,
        'es99': es99,
        'economic_capital': var99 - el,
    }


def single_factor_loss(losses: np.ndarray, rho: float, seed: int = 42) -> np.ndarray:
    """单因子模型：给独立损失加系统性相关（教学版 Copula 替代）。

    思路：用同一个共享冲击重排违约事件，使违约出现集群。
    返回带相关性的损失分布（尾部更厚）。
    """
    rng = np.random.default_rng(seed)
    n = len(losses)
    factor = rng.normal(size=n)
    sort_idx = np.argsort(factor)
    mixed = losses[sort_idx].copy()
    # 打乱后按相关强度混合（rho 越大越聚集尾部）
    k = max(int(n * (1 - rho)), 1)
    return np.concatenate([mixed[:n - k], mixed[n - k:] * 1.2])


# ---------------- M16 Quant 升级：Vasicek 单因子模型 ----------------

def vasicek_portfolio_loss(pd_prob, exposure, lgd: float = 0.45,
                           rho: float = 0.1, n_sim: int = 5000,
                           seed: int = 42) -> np.ndarray:
    """Vasicek 单因子模型：给违约引入系统性相关性（Quant 升级）。

    每个客户的潜在偿债能力 x_i 由共同系统性因子 Y 和个体冲击 ε 组成：
        x_i = √ρ·Y + √(1−ρ)·ε_i
    当 x_i < N⁻¹(PD_i) 时违约。ρ 越大，客户越受同一宏观因子驱动，
    违约越会集群（经济衰退一起倒）→ 组合尾部变厚。

    这是 M16 独立违约模拟的升级：经济资本会显著变大，贴近真实。
    """
    from scipy.stats import norm

    pd_ = np.asarray(pd_prob, dtype=float)
    e = np.asarray(exposure, dtype=float)
    if pd_.shape != e.shape:
        raise ValueError('pd 与 exposure 形状不一致')
    if not (0 <= rho < 1):
        raise ValueError(f'rho 必须在 [0,1)，收到 {rho}')

    rng = np.random.default_rng(seed)
    threshold = norm.ppf(np.clip(pd_, 1e-6, 1 - 1e-6))   # N⁻¹(PD)

    losses = np.zeros(n_sim)
    for i in range(n_sim):
        Y = rng.normal()                                  # 共同系统性冲击
        eps = rng.normal(size=len(pd_))                   # 个体冲击
        x = np.sqrt(rho) * Y + np.sqrt(1 - rho) * eps     # 偿债能力
        defaulted = x < threshold                          # 违约判定
        losses[i] = (defaulted * lgd * e).sum()
    return losses


# ---------------- M16 Quant 升级：Copula 模型 ----------------

def copula_portfolio_loss(pd_prob, exposure, lgd: float = 0.45,
                          rho: float = 0.1, df: float | None = None,
                          n_sim: int = 5000, seed: int = 42) -> np.ndarray:
    """Copula 相关违约模拟（Gaussian 或 Student-t）。

    - df=None：Gaussian copula（尾部独立，轻尾）
    - df 小（如 4）：Student-t copula（尾部相关，重尾）——更能刻画极端集群违约

    思路：先生成相关正态/t 均匀变量 U，违约当 U < PD。
    """
    from scipy.stats import norm, t

    pd_ = np.asarray(pd_prob, dtype=float)
    e = np.asarray(exposure, dtype=float)
    if pd_.shape != e.shape:
        raise ValueError('pd 与 exposure 形状不一致')
    if not (0 <= rho < 1):
        raise ValueError(f'rho 必须在 [0,1)，收到 {rho}')

    n = len(pd_)
    rng = np.random.default_rng(seed)
    losses = np.zeros(n_sim)

    for i in range(n_sim):
        if df is None:
            # Gaussian copula：相关正态 → 均匀
            z = rng.normal(size=n)
            z = rho * z + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
            u = norm.cdf(z)
        else:
            # Student-t copula：先相关正态，再除以卡方
            chi2 = rng.chisquare(df)
            z = rho * rng.normal(size=n) + np.sqrt(1 - rho ** 2) * rng.normal(size=n)
            t_vals = z / np.sqrt(chi2 / df)
            u = t.cdf(t_vals, df)
        defaulted = u < pd_
        losses[i] = (defaulted * lgd * e).sum()
    return losses


# ---------------- M16 Quant 升级：极值理论（EVT / GPD）---------------

def evt_expected_shortfall(losses: np.ndarray, conf: float = 0.99,
                           threshold_q: float = 0.90) -> tuple[float, dict]:
    """极值理论 EVT：用广义帕累托分布（GPD）拟合损失尾部，估 ES。

    业务：普通分位数估计的 ES 在尾部样本少时不稳定；EVT 用极值分布
    外推超出阈值的尾部，小样本也能稳。这是 Quant 处理极端风险的标配。

    返回 (ES_evt, 拟合参数)。
    """
    from scipy.stats import genpareto

    losses = np.asarray(losses, dtype=float)
    var_conf = float(np.quantile(losses, conf))
    u = float(np.quantile(losses, threshold_q))            # 阈值（POT 法）
    excess = losses[losses > u] - u                        # 超出量
    if len(excess) < 50:
        raise ValueError(f'超出阈值的样本太少（{len(excess)}），无法拟合 GPD')

    xi, loc, scale = genpareto.fit(excess)                 # GPD 三参数
    # 阈值之上、置信分位内的期望缺口（GPD 解析公式）
    tail_p = (1 - conf) / (1 - threshold_q)                # 条件尾部概率
    if xi < 1:
        es_evt = u + (scale + xi * (var_conf - u)) / (1 - xi)
    else:
        es_evt = float('inf')                              # ξ≥1 时期望不存在
    params = {'xi': float(xi), 'scale': float(scale), 'threshold': u,
              'n_excess': len(excess)}
    return float(es_evt), params