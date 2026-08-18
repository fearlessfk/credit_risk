"""M13 生产代码：IRB 资本计量（巴塞尔 III 零售公式）。

IRB（Internal Ratings-Based）用银行自己的 PD/LGD/EAD 模型算监管资本。

公式（零售）：
    K = LGD × N[(N⁻¹(PD) + √ρ·N⁻¹(0.999)) / √(1−ρ)] − LGD × PD
    ρ = 0.03 + 0.16·exp(−35·PD)    零售相关性曲线（监管给）
    RWA = 12.5 × K × EAD            ← 12.5 = 1/8%，保证 8%·RWA = K·EAD
    资本 = RWA × 最低资本充足率（默认 8%）= K × EAD

概念：K 是"非预期损失率"（99.9% VaR 减去期望损失），资本兜的是极端损失。
12.5 因子是巴塞尔框架的记账桥梁：把"每单位 EAD 的资本要求 K"换算成
标准法可比的 RWA 口径（修正记录 2026-08-18，此前漏乘导致资本低估 12.5 倍）。
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def retail_correlation(pd_prob) -> np.ndarray:
    """零售相关性曲线 ρ = 0.03 + 0.16·exp(−35·PD)。"""
    pd = np.asarray(pd_prob, dtype=float)
    return 0.03 + 0.16 * np.exp(-35 * pd)


def irb_retail_capital(pd_prob, lgd: float, correlation=None,
                       confidence: float = 0.999) -> np.ndarray:
    """IRB 零售资本要求率 K（非预期损失率）。

    参数
    ----
    pd_prob : 违约概率数组
    lgd : 违约损失率（0~1）
    correlation : 相关性数组；None 用监管零售曲线
    confidence : 置信水平（监管 0.999）
    """
    pd = np.asarray(pd_prob, dtype=float)
    if lgd < 0 or lgd > 1:
        raise ValueError(f'LGD 必须在 [0,1]，收到 {lgd}')
    if not (0 < confidence < 1):
        raise ValueError(f'confidence 必须在 (0,1)，收到 {confidence}')

    pd = np.clip(pd, 1e-6, 0.999)      # 防 log/除零
    if correlation is None:
        correlation = retail_correlation(pd)

    inv_n = norm.ppf(pd)                              # N⁻¹(PD)
    g = (inv_n + np.sqrt(correlation) * norm.ppf(confidence)) / np.sqrt(1 - correlation)
    k = lgd * norm.cdf(g) - lgd * pd                  # 非预期损失率
    return k


def rwa_and_capital(pd_prob, ead, lgd: float = 0.45,
                    capital_ratio: float = 0.08,
                    correlation=None) -> dict:
    """RWA 与资本：RWA = 12.5 × K × EAD，资本 = RWA × 资本充足率。

    当 capital_ratio=8% 时，资本恰等于 K×EAD（监管设计如此：
    12.5 = 1/0.08，使 IRB 资本与标准法在同一充足率框架下可比）。
    """
    pd = np.asarray(pd_prob, dtype=float)
    e = np.asarray(ead, dtype=float)
    if pd.shape != e.shape:
        raise ValueError(f'pd 形状 {pd.shape} 与 ead 形状 {e.shape} 不一致')
    if not (0 < capital_ratio <= 1):
        raise ValueError(f'capital_ratio 必须在 (0,1]，收到 {capital_ratio}')

    k = irb_retail_capital(pd, lgd, correlation=correlation)
    rwa = 12.5 * k * e
    return {
        'k': k,
        'rwa_total': float(rwa.sum()),
        'capital': float(rwa.sum() * capital_ratio),
        'ecl_total': float((pd * lgd * e).sum()),
    }