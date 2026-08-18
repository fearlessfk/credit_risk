"""M11 生产代码：IFRS9 预期信用损失（ECL）。

ECL = PD × LGD × EAD，把评分卡的风险预测换算成钱（用于计提拨备）。

因子说明：
- PD  = Probability of Default（违约概率）——来自评分卡 / Logistic predict_proba
- LGD = Loss Given Default（违约损失率）——本项目缺 recoveries，用参数假设
- EAD = Exposure At Default（违约敞口）——本项目缺动态余额，用贷款金额近似

Stage 1/2/3（IFRS9 三阶段）：
- Stage 1：信用未显著恶化 → 12 个月 ECL（短期）
- Stage 2：信用显著恶化   → lifetime ECL（×期限系数）
- Stage 3：已违约         → 全额 ECL
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ecl_per_loan(pd_prob, exposure, lgd: float = 0.45) -> np.ndarray:
    """单笔 ECL = PD × LGD × EAD。"""
    p = np.asarray(pd_prob, dtype=float)
    e = np.asarray(exposure, dtype=float)
    if p.shape != e.shape:
        raise ValueError(f'pd 形状 {p.shape} 与 exposure 形状 {e.shape} 不一致')
    if lgd < 0 or lgd > 1:
        raise ValueError(f'LGD 必须在 [0,1]，收到 {lgd}')
    return p * lgd * e


def portfolio_ecl(pd_prob, exposure, lgd: float = 0.45) -> dict:
    """组合 ECL 汇总：总 ECL、平均 ECL、ECL 占组合比。"""
    ecl = ecl_per_loan(pd_prob, exposure, lgd)
    total_exp = float(np.asarray(exposure).sum())
    return {
        'ecl_total': float(ecl.sum()),
        'ecl_mean': float(ecl.mean()),
        'ecl_per_loan': ecl,
        'ecl_ratio': float(ecl.sum() / total_exp) if total_exp else 0.0,
    }


def assign_stage(pd_prob, q1: float = 0.7, q2: float = 0.9,
                 seed: int = 42) -> np.ndarray:
    """按 PD 分位数切 IFRS9 三阶段（教学简化，生产用逾期天数+PD）。

    返回 1/2/3 数组：<q1=Stage1, q1~q2=Stage2, >=q2=Stage3。
    """
    p = np.asarray(pd_prob, dtype=float)
    t1, t2 = np.quantile(p, [q1, q2])
    return np.where(p >= t2, 3, np.where(p >= t1, 2, 1))


def ecl_with_stage(pd_prob, exposure, lgd: float = 0.45,
                   tenor_stage2: float = 2.0) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """按 Stage 区分期限后算 ECL。

    Stage1 提 12 个月（×1）；Stage2 提 lifetime（×tenor_stage2）；
    Stage3 已违约（教学近似 ×1；严格做法是按 lifetime PD 全额计量且利息停止计提）。

    返回 (ecl_stage, stage, 汇总表)。
    """
    stage = assign_stage(pd_prob)
    tenor = np.where(stage == 2, tenor_stage2, 1.0)
    ecl = ecl_per_loan(pd_prob, exposure, lgd) * tenor

    tbl = pd.DataFrame({'stage': stage, 'ecl': ecl}).groupby('stage')['ecl'].agg(
        ['count', 'sum']).round(2)
    return ecl, stage, tbl


# ---------------- M12: ECL 归因（Attribution） ----------------

def attribute_ecl(loans: pd.DataFrame, ecl: np.ndarray, feature: str,
                  exposure_col: str = 'loan_amnt') -> pd.DataFrame:
    """按特征分组归因 ECL（M12）。

    返回列：n / ecl / exp / ecl_share / exp_share / ecl_per_cust
    - ecl_share = 本组 ECL 占总量百分比（贡献）
    - exp_share = 本组敞口占总量百分比
    - ecl_per_cust = 人均 ECL（单笔风险）

    用法：attribute_ecl(oot, ecl_per_loan, 'purpose')
    """
    if len(loans) != len(ecl):
        raise ValueError(f'loans 行数 {len(loans)} 与 ecl 长度 {len(ecl)} 不一致')
    if feature not in loans.columns:
        raise ValueError(f'loans 缺少特征列 {feature}')

    grp = pd.DataFrame({
        'group': loans[feature],
        'ecl': np.asarray(ecl, dtype=float),
        'exp': np.asarray(loans[exposure_col], dtype=float),
    })
    g = grp.groupby('group', observed=True).agg(
        n=('ecl', 'count'), ecl=('ecl', 'sum'), exp=('exp', 'sum'))
    g['ecl_share'] = (g['ecl'] / g['ecl'].sum() * 100).round(2)
    g['exp_share'] = (g['exp'] / g['exp'].sum() * 100).round(2)
    g['ecl_per_cust'] = (g['ecl'] / g['n']).round(0)
    return g.sort_values('ecl', ascending=False)


def concentration_share(g: pd.DataFrame, top_k: int = 5) -> dict:
    """风险集中度：ECL 贡献最大的 top_k 组累计占比。

    返回 {top_groups, top_share, n_groups}。
    高集中度 = 少数组贡献大部分损失 → 组合脆弱（风险集中在少数客群）。
    """
    if 'ecl_share' not in g.columns:
        raise ValueError('需要 attribute_ecl 的输出（含 ecl_share）')
    sorted_g = g.sort_values('ecl', ascending=False)
    top = sorted_g.head(top_k)
    return {
        'top_groups': list(top.index),
        'top_share': float(top['ecl_share'].sum()),
        'n_groups': int(len(g)),
    }


# ---------------- M11 Quant 升级：Markov 链 PD 期限结构 ----------------

def pd_term_structure(pd_1y, horizon: int, n_states: int = 3) -> np.ndarray:
    """Markov 链多年期违约概率（Quant 升级：从 1 年期静态 PD 到期限结构）。

    三状态（健康/恶化/违约）转移矩阵的 t 年幂：
    - 健康 S: 1 年后 90% 留在健康，PD 进入恶化，其余违约
    - 恶化 D: 1 年后 60% 留在恶化，其余违约
    - 违约 F: 吸收态（进去了出不来）

    用 (健康, 恶化) 的初始占比 [1, 0]，逐年乘矩阵，累加违约概率。
    """
    if not (0 < pd_1y < 1):
        raise ValueError(f'pd_1y 必须在 (0,1)，收到 {pd_1y}')
    if horizon <= 0:
        raise ValueError(f'horizon 必须 > 0，收到 {horizon}')

    # 转移矩阵（3×3）：行=当前状态，列=下期状态
    p_h = 1.0 - pd_1y          # 健康 → 恶化 + 违约 的总概率
    p_d_default = 0.4          # 恶化每年违约概率（比健康高）
    T = np.array([
        [1.0 - p_h, p_h * 0.7, p_h * 0.3],   # 健康 → 健康/恶化/违约
        [0.0, 1.0 - p_d_default, p_d_default],  # 恶化 → 恶化/违约
        [0.0, 0.0, 1.0],                      # 违约 → 违约（吸收）
    ])

    state = np.array([1.0, 0.0, 0.0])       # 从健康出发
    cum_pd = np.zeros(horizon)
    for t in range(horizon):
        state = state @ T                    # 状态 × 转移矩阵
        cum_pd[t] = state[2]                 # 到第 t+1 年已违约的累计概率
    return cum_pd


# ---------------- M11 Quant 升级：Beta LGD 分布 ----------------

def lgd_beta_params(mean_lgd: float, std_lgd: float) -> tuple[float, float]:
    """Beta 分布 LGD：由均值/标准差矩匹配求 α、β。

    Beta(α,β) 定义在 [0,1]，适合 LGD（0=全回收，1=全损失）。
    矩匹配：mean=α/(α+β)，var=αβ/[(α+β)²(α+β+1)]。
    """
    if not (0 < mean_lgd < 1):
        raise ValueError(f'mean_lgd 必须在 (0,1)，收到 {mean_lgd}')
    if std_lgd <= 0:
        raise ValueError(f'std_lgd 必须 > 0，收到 {std_lgd}')

    var = std_lgd ** 2
    const = mean_lgd * (1 - mean_lgd) / var - 1
    if const <= 0:
        raise ValueError('std_lgd 太大，矩匹配不合法（方差超 Beta 分布上限）')
    alpha = mean_lgd * const
    beta = (1 - mean_lgd) * const
    return alpha, beta


def lgd_beta_samples(mean_lgd: float, std_lgd: float, n: int,
                     seed: int = 42) -> np.ndarray:
    """从 Beta(α,β) 抽 n 个 LGD 样本（不确定性建模，取代固定 0.45）。"""
    alpha, beta = lgd_beta_params(mean_lgd, std_lgd)
    rng = np.random.default_rng(seed)
    return rng.beta(alpha, beta, n)