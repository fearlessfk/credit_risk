"""M14 生产代码：压力测试（Stress Testing）。

业务：假设极端宏观情景，看 PD/ECL/资本怎么变，资本是否还能守住底线。

本模块用简化压力模型：宏观冲击 = PD 整体放大（×1.5 轻度 / ×2.0 重度 / ×3.0 极端）。
真实项目用宏观回归（GDP/失业率/房价 → PD），此处做方法演示。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def stress_pd(pd_prob, multiplier: float) -> np.ndarray:
    """宏观冲击：PD 整体放大，clip 到 [0,1]。"""
    pd_ = np.asarray(pd_prob, dtype=float)
    if multiplier < 1:
        raise ValueError(f'multiplier 必须 >= 1（压力是放大风险），收到 {multiplier}')
    return np.clip(pd_ * multiplier, 0.0, 1.0)


def stress_scenarios(pd_prob, ead, lgd: float = 0.45,
                     multipliers=(1.5, 2.0, 3.0)) -> pd.DataFrame:
    """对每个压力情景算 ECL 与资本，返回对比表。

    列：scenario / pd_multiplier / ecl / ecl_chg_pct / capital / cap_chg_pct
    """
    from src.ecl import portfolio_ecl
    from src.irb import rwa_and_capital

    pd_ = np.asarray(pd_prob, dtype=float)
    e = np.asarray(ead, dtype=float)

    base_ecl = portfolio_ecl(pd_, e, lgd)['ecl_total']
    base_cap = rwa_and_capital(pd_, e, lgd)['capital']

    rows = [{
        'scenario': '基准',
        'pd_multiplier': 1.0,
        'ecl': round(base_ecl, 0),
        'ecl_chg_pct': 0.0,
        'capital': round(base_cap, 0),
        'cap_chg_pct': 0.0,
    }]
    for m in multipliers:
        ps = stress_pd(pd_, m)
        ecl = portfolio_ecl(ps, e, lgd)['ecl_total']
        cap = rwa_and_capital(ps, e, lgd)['capital']
        rows.append({
            'scenario': f'压力×{m:g}',
            'pd_multiplier': m,
            'ecl': round(ecl, 0),
            'ecl_chg_pct': round((ecl / base_ecl - 1) * 100, 1) if base_ecl else 0.0,
            'capital': round(cap, 0),
            'cap_chg_pct': round((cap / base_cap - 1) * 100, 1) if base_cap else 0.0,
        })
    return pd.DataFrame(rows)


def capital_adequacy_check(capital: float, rwa: float,
                           min_ratio: float = 0.08) -> tuple[bool, float]:
    """资本充足率检查：capital / rwa >= min_ratio？

    返回 (通过与否, 实际充足率)。
    """
    if rwa <= 0:
        raise ValueError('rwa 必须 > 0')
    ratio = capital / rwa
    return ratio >= min_ratio, round(float(ratio), 4)


# ---------------- M14 Quant 升级：宏观情景回归 ----------------

def macro_scenario_pd(pd_base, beta_macro: float, macro_shock: float,
                      macro_values=None) -> np.ndarray:
    """宏观情景回归：PD 通过 logit 与宏观因子连接（Quant 升级）。

    从简单'PD×倍数'升级为经济结构：
        logit(PD) = logit(PD_base) − β_macro × macro
    macro = 经济增长率（如 GDP 变化）。负增长（宏观恶化）→ −β×macro>0
    → logit 上升 → PD 上升。

    参数
    ----
    pd_base : 基准违约概率数组
    beta_macro : 宏观敏感系数（正值：衰退推高违约）
    macro_shock : 宏观冲击（经济增长率，如 -0.03 = GDP 下滑 3%）
    macro_values : 可选，每个客户的宏观因子值；None 则全体用同一 shock
    """
    pd_ = np.asarray(pd_base, dtype=float)
    pd_ = np.clip(pd_, 1e-6, 1 - 1e-6)          # 防 logit 除零

    if macro_values is None:
        macro = np.full_like(pd_, macro_shock)  # 全体同一宏观冲击
    else:
        macro = np.asarray(macro_values, dtype=float)
        if macro.shape != pd_.shape:
            raise ValueError('macro_values 形状必须与 pd_base 一致')

    logit = np.log(pd_ / (1 - pd_))             # logit(PD)
    logit_stressed = logit - beta_macro * macro # 宏观恶化(负增长) → logit 上升
    return 1.0 / (1.0 + np.exp(-logit_stressed))  # 转回概率


def stress_scenarios_macro(pd_base, ead, lgd: float = 0.45,
                           beta_macro: float = 1.0) -> pd.DataFrame:
    """宏观情景压力测试：轻度/重度/极端三档宏观冲击。

    宏观冲击（ΔGDP 近似）：-1% 轻度 / -3% 重度 / -6% 极端。
    """
    from src.ecl import portfolio_ecl
    from src.irb import rwa_and_capital

    pd_ = np.asarray(pd_base, dtype=float)
    e = np.asarray(ead, dtype=float)

    base_ecl = portfolio_ecl(pd_, e, lgd)['ecl_total']
    base_cap = rwa_and_capital(pd_, e, lgd)['capital']

    rows = [{
        'scenario': '基准', 'macro_shock': 0.0,
        'ecl': round(base_ecl, 0), 'ecl_chg_pct': 0.0,
        'capital': round(base_cap, 0), 'cap_chg_pct': 0.0,
    }]
    for name, shock in [('轻度', -0.01), ('重度', -0.03), ('极端', -0.06)]:
        ps = macro_scenario_pd(pd_, beta_macro, shock)
        ecl = portfolio_ecl(ps, e, lgd)['ecl_total']
        cap = rwa_and_capital(ps, e, lgd)['capital']
        rows.append({
            'scenario': name, 'macro_shock': shock,
            'ecl': round(ecl, 0),
            'ecl_chg_pct': round((ecl / base_ecl - 1) * 100, 1) if base_ecl else 0.0,
            'capital': round(cap, 0),
            'cap_chg_pct': round((cap / base_cap - 1) * 100, 1) if base_cap else 0.0,
        })
    return pd.DataFrame(rows)