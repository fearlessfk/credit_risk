"""Master Scale：评分刻度 → 风险等级 → 每级校准 PD（欧洲银行 PD 模型标配交付物）。

业务
----
银行不直接消费连续分数：先把分数切成 10~20 个等级（Master Scale），
IRB 资本、IFRS9 Stage 划分、监控报告全部挂在这张刻度上。
每级有两个概率：模型平均 PD（预测）和实际违约率（观察），两者的比值
就是该级的校准因子——监管要求等级 PD 与长期 central tendency 对齐。

诚实边界（面试要点）
--------------------
真正的"等级迁移矩阵"（transition matrix）需要**同一笔贷款在多个时点
重新打分**（panel 数据）。本数据集是发放时点截面（origination cross-section），
每笔贷款只出现一次，loan-level 迁移不可识别。
这里的等价物是：
1. grade_mix_by_year —— 各发放年份的等级构成漂移（组合结构变化）
2. grade_default_rate_by_year —— 每等级在各年份的实际违约率（等级质量稳定性）
两者合起来回答同一个问题："这张刻度随时间稳不稳"。真实银行用
季度重打分的存量组合做真迁移矩阵，方法同理。

用法
----
    ms = build_master_scale(scores, pds, y, n_grades=12)
    grades = assign_grades(scores, ms)
    mix = grade_mix_by_year(df_with_year, grades)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_master_scale(scores, pds, y=None, n_grades: int = 12,
                       ascending_risk: bool = False) -> pd.DataFrame:
    """把连续分数切成 n_grades 个等级，产出 master scale 主表。

    分界用分数的等频分位数（每级样本量接近，满足监管"每级足够 populated"）。
    等级命名：1 = 最好（高分低险），n = 最差——与外部评级方向一致。

    参数
    ----
    scores : 评分卡总分（越高越好）
    pds : 对应的模型预测 PD
    y : 对应的实际 Default 0/1；None 则跳过实际违约率列
    n_grades : 等级数（行业 10~20）
    ascending_risk : True 时等级 1 = 最差（默认 False：1 = 最好）

    返回 DataFrame（index=grade）：
    score_lo / score_hi / n / pct / mean_pd / bad_rate / calib_ratio
    calib_ratio = 实际违约率 / 模型 PD（>1 = 该级模型偏乐观，需要上调）。
    """
    s = np.asarray(scores, dtype=float)
    p = np.asarray(pds, dtype=float)
    if s.shape != p.shape:
        raise ValueError(f'scores 形状 {s.shape} 与 pds 形状 {p.shape} 不一致')
    if n_grades < 2:
        raise ValueError(f'n_grades 必须 >= 2，收到 {n_grades}')

    if y is not None:
        yy = np.asarray(y, dtype=float)
        if yy.shape != s.shape:
            raise ValueError('y 与 scores 形状不一致')

    # 等频分位切级：每级 ~1/n_grades 的样本
    qs = np.linspace(0, 1, n_grades + 1)
    edges = np.unique(np.quantile(s, qs))
    # codes: 0 = 最低分（最差）... n-1 = 最高分（最好）
    codes = np.clip(np.searchsorted(edges, s, side='right') - 1, 0, len(edges) - 2)
    # 统一成"1=最好，数字大=风险高"（与外部评级方向一致）
    n_levels = len(edges) - 1
    grade = (n_levels - codes) if not ascending_risk else (codes + 1)

    rows = []
    n_total = len(s)
    for g in range(1, int(grade.max()) + 1):
        m = grade == g
        if not m.any():
            continue
        rec = {
            'grade': g,
            'score_lo': float(np.min(s[m])),
            'score_hi': float(np.max(s[m])),
            'n': int(m.sum()),
            'pct': round(float(m.mean()), 4),
            'mean_pd': round(float(p[m].mean()), 4),
        }
        if y is not None:
            rec['bad_rate'] = round(float(yy[m].mean()), 4)
            rec['calib_ratio'] = (round(float(yy[m].mean() / p[m].mean()), 4)
                                  if p[m].mean() > 0 else np.nan)
        rows.append(rec)
    return pd.DataFrame(rows).set_index('grade')


def assign_grades(scores, ms: pd.DataFrame,
                  ascending_risk: bool = False) -> np.ndarray:
    """按已建好的 master scale 给新分数定级（生产打分用）。"""
    s = np.asarray(scores, dtype=float)
    lo = ms['score_lo'].to_numpy()
    hi = ms['score_hi'].to_numpy()
    # ms 行可能乱序：先按 score_lo 升序排（idx 0 = 最低分 = 最差）
    order = np.argsort(lo)
    lo_s = lo[order]
    idx = np.clip(np.searchsorted(lo_s, s, side='right') - 1, 0, len(lo_s) - 1)
    # idx 0 = 最差分数段 -> 最大等级号（1=最好，数字大=风险高）
    n_levels = len(lo_s)
    grades = (n_levels - idx) if not ascending_risk else (idx + 1)
    return grades.astype(int)


def grade_mix_by_year(df: pd.DataFrame, grades, year_col: str = 'issue_d',
                      grade_name: str = 'grade') -> pd.DataFrame:
    """各发放年份的等级构成（%）：组合结构随时间的漂移。

    列 = 等级，行 = 年份，值 = 该年发放贷款中此等级占比（%）。
    """
    if year_col not in df.columns:
        raise ValueError(f'缺少时间列 {year_col}')
    year = pd.to_datetime(df[year_col]).dt.year
    g = pd.Series(np.asarray(grades, dtype=int), index=df.index)
    mix = (pd.crosstab(year, g, normalize='index') * 100).round(2)
    mix.columns = [f'{grade_name}_{c}' for c in mix.columns]
    return mix


def grade_default_rate_by_year(df: pd.DataFrame, grades, target: str = 'Default',
                               year_col: str = 'issue_d',
                               min_n: int = 200) -> pd.DataFrame:
    """每等级在各年份的实际违约率：等级质量的时间稳定性（等级级 backtesting）。

    min_n 以下的格子标 NaN（样本太少不看，监管惯例）。
    解读：若某等级违约率逐年系统性上升 → 该级 PD 校准失效，触发重校准。
    """
    if year_col not in df.columns:
        raise ValueError(f'缺少时间列 {year_col}')
    if target not in df.columns:
        raise ValueError(f'缺少目标列 {target}')

    year = pd.to_datetime(df[year_col]).dt.year
    g = pd.Series(np.asarray(grades, dtype=int), index=df.index)
    t = pd.Series(pd.to_numeric(df[target], errors='coerce'), index=df.index)

    stat = (pd.DataFrame({'year': year, 'grade': g, 'y': t})
            .groupby(['grade', 'year'])['y']
            .agg(['mean', 'count']))
    stat['mean'] = stat['mean'].where(stat['count'] >= min_n)
    table = stat['mean'].unstack('year').round(4)
    table.columns = [f'{c}' for c in table.columns]
    return table
