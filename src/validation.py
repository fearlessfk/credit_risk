"""
M7 生产代码：OOT 区分度验证（KS / AUC）。
M8 生产代码：校准（H-L）+ 稳定性（PSI）。

业务：模型上线前必须通过三维验证——区分度（M7，能不能分开）、
校准（M8，绝对概率准不准）、稳定性（M8，随时间漂移多少）。

用法
----
    # 区分度
    report = discrimination_report(clf, X_train, y_train, X_oot, y_oot)

    # 校准 + 稳定性
    _, hl_stat, hl_p = hl_test(y_oot, p_oot)
    psi_val = psi(score_train, score_oot)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score


def ks(y_true, p_prob) -> float:
    """手写 KS：好坏两组累计占比曲线差的最大值。

    KS = max_t | cumBad_pct(t) - cumGood_pct(t) |，样本按预测概率升序排列。
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_prob, dtype=float)
    if y.shape != p.shape:
        raise ValueError(f'y 形状 {y.shape} 与 p 形状 {p.shape} 不一致')
    if set(np.unique(y)).issubset({0, 1}) is False:
        raise ValueError('y 只能是 0/1（违约=1）')

    df = pd.DataFrame({'y': y, 'p': p}).sort_values('p').reset_index(drop=True)
    df['bad'] = df['y'].cumsum()
    df['good'] = (1 - df['y']).cumsum()
    bad_total, good_total = float(df['bad'].iloc[-1]), float(df['good'].iloc[-1])
    if bad_total == 0 or good_total == 0:
        raise ValueError('样本里必须同时包含好坏客户才能算 KS')
    df['bad_pct'] = df['bad'] / bad_total
    df['good_pct'] = df['good'] / good_total
    return float((df['bad_pct'] - df['good_pct']).abs().max())


def _kolmogorov_survival(x) -> float:
    """Kolmogorov 分布的生存函数 Q(x) = 2·Σ_{k=1}^∞ (-1)^(k-1) e^(-2k²x²)。

    这是 KS 检验 p 值的渐近基础（两样本、大样本）。
    """
    x = float(x)
    if x <= 0:
        return 1.0
    k = np.arange(1, 2000, dtype=float)
    terms = 2.0 * (-1) ** (k - 1) * np.exp(-2.0 * k ** 2 * x ** 2)
    return float(np.clip(terms.sum(), 0.0, 1.0))


def ks_p_value(y_true, p_prob) -> float:
    """两样本 KS 检验的渐近 p 值（Quant 升级：从'看 KS 数值'到'看显著性'）。

    使用 Smirnov 渐近公式：λ = (√n_eff + 0.12 + 0.11/√n_eff)·D
    p = Q_KS(λ)。n_eff = n1·n2/(n1+n2)（好坏两组样本量）。

    业务：KS 数值本身无法判断是否'显著'，p<0.05 才说明模型排序能力
    统计上可靠（好坏分布显著不同）。
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_prob, dtype=float)
    n1 = int((y == 1).sum())          # 坏人数
    n0 = int((y == 0).sum())          # 好人数
    if n1 == 0 or n0 == 0:
        raise ValueError('必须同时包含好坏客户才能算 p 值')

    d = ks(y, p)
    n_eff = n1 * n0 / (n1 + n0)
    lam = (np.sqrt(n_eff) + 0.12 + 0.11 / np.sqrt(n_eff)) * d
    return _kolmogorov_survival(lam)


def _proba_positive(model, X) -> np.ndarray:
    p = np.asarray(model.predict_proba(X), dtype=float)
    return p[:, 1] if p.ndim == 2 else p


def discrimination_report(clf, X_train, y_train, X_oot, y_oot) -> pd.DataFrame:
    """train/OOT 的 KS、AUC 对比报告。OOT 只 predict（防 look-ahead）。"""
    y_tr = np.asarray(y_train)
    y_ot = np.asarray(y_oot)

    p_tr = _proba_positive(clf, X_train)
    p_ot = _proba_positive(clf, X_oot)

    return pd.DataFrame({
        'data': ['train', 'OOT'],
        'KS':   [round(ks(y_tr, p_tr), 4), round(ks(y_ot, p_ot), 4)],
        'AUC':  [
            round(float(roc_auc_score(y_tr, p_tr)), 4),
            round(float(roc_auc_score(y_ot, p_ot)), 4),
        ],
    })


# ---------------- M8: 校准（H-L） ----------------

def hl_test(y_true, p_pred, n_bins: int = 10):
    """手写 Hosmer-Lemeshow 检验：分组预测 vs 实际的偏离。

    返回 (分组表 DataFrame, 统计量 float, p值 float)。
    解读：p > 0.05 校准合格；p < 0.05 预测概率系统性偏离实际。
    实现要点：qcut 升序分 10 组，组内比'预测违约数' vs '实际违约数'。
    """
    y = np.asarray(y_true)
    p = np.asarray(p_pred)
    if y.shape != p.shape:
        raise ValueError(f'y 形状 {y.shape} 与 p 形状 {p.shape} 不一致')

    dfh = pd.DataFrame({'y': y, 'p': p}).sort_values('p')
    dfh['bin'] = pd.qcut(dfh['p'], n_bins, duplicates='drop')
    g = dfh.groupby('bin', observed=True).agg(
        n=('y', 'count'),
        actual=('y', 'sum'),
        pred=('p', 'mean'),
    )
    g['expected'] = g['n'] * g['pred']          # 预测违约人数 = Σp
    g['actual_rate'] = g['actual'] / g['n']
    num = (g['actual'] - g['expected']) ** 2
    denom = g['expected'] * (1 - g['pred'])
    g['hl_term'] = num / denom.replace(0, np.nan)

    stat = float(g['hl_term'].sum())
    dof = max(len(g) - 2, 1)
    pval = float(chi2.sf(stat, dof))
    return g.round(4), round(stat, 4), round(pval, 4)


# ---------------- M8: 稳定性（PSI） ----------------

def psi(expected, actual, n_bins: int = 10, eps: float = 1e-6) -> float:
    """手写 PSI：基准分布 vs 当前分布的占比偏离。

    解读：<0.1 稳定；0.1~0.25 需关注；>0.25 大漂移。
    用基准分布的十分位边界切两分布（保证同箱可比），eps 防 log(0)/除 0。
    分数与概率是单调变换，PSI 结果一致。
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)

    _, edges = pd.qcut(exp, n_bins, duplicates='drop', retbins=True)
    e_cut = pd.cut(exp, bins=edges, include_lowest=True)
    a_cut = pd.cut(act, bins=edges, include_lowest=True)

    e_cnt = e_cut.value_counts().reindex(e_cut.categories, fill_value=0)
    a_cnt = a_cut.value_counts().reindex(a_cut.categories, fill_value=0)
    e_pct = e_cnt / e_cnt.sum()
    a_pct = a_cnt / a_cnt.sum()

    term = (a_pct - e_pct) * np.log((a_pct + eps) / (e_pct + eps))
    return float(term.sum())


# ---------------- P1: Bootstrap 置信区间 ----------------

def bootstrap_metrics(y_true, p_pred, n_boot: int = 200, seed: int = 42,
                      ci: float = 0.95) -> dict:
    """AUC / KS 的 bootstrap 置信区间（把点估计升级为区间估计）。

    业务：OOT AUC 0.6585 是点估计，无置信区间无法回答"和 0.65 的差异
    是不是噪声"。bootstrap 重采样 n_boot 次，返回均值与 CI 上下界。
    解读：CI 不含 0.5 → 区分度显著；两个模型 CI 大量重叠 → 差异不显著。
    """
    y = np.asarray(y_true)
    p = np.asarray(p_pred, dtype=float)
    if y.shape != p.shape:
        raise ValueError('y 与 p 形状不一致')
    if n_boot < 10:
        raise ValueError(f'n_boot 至少 10，收到 {n_boot}')

    rng = np.random.default_rng(seed)
    n = len(y)
    aucs, kss = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], p[idx]
        if len(np.unique(yb)) < 2:
            continue                        # 重采样后单类，跳过
        aucs.append(roc_auc_score(yb, pb))
        kss.append(ks(yb, pb))

    alpha = (1 - ci) / 2
    return {
        'auc': round(float(np.mean(aucs)), 4),
        'auc_lo': round(float(np.quantile(aucs, alpha)), 4),
        'auc_hi': round(float(np.quantile(aucs, 1 - alpha)), 4),
        'ks': round(float(np.mean(kss)), 4),
        'ks_lo': round(float(np.quantile(kss, alpha)), 4),
        'ks_hi': round(float(np.quantile(kss, 1 - alpha)), 4),
        'n_boot': len(aucs),
    }


# ---------------- P1: 特征级 CSI（Characteristic Stability Index） ----------------

def csi(train_woe: pd.Series, oot_woe: pd.Series, eps: float = 1e-6) -> float:
    """特征级 CSI：单个 WOE 特征在 train vs OOT 的分箱占比漂移。

    与 PSI 的区别：PSI 看总分漂移（一个数字），CSI 逐特征看——
    哪个特征的客群构成在漂，直接指导重分箱/剔除决策。
    WOE 编码后每箱是离散值，按唯一值分组（无需 qcut）。
    解读阈值与 PSI 一致：<0.1 稳定 / 0.1~0.25 关注 / >0.25 大漂移。
    """
    a = pd.Series(np.asarray(train_woe, dtype=float)).value_counts(normalize=True)
    b = pd.Series(np.asarray(oot_woe, dtype=float)).value_counts(normalize=True)
    idx = a.index.union(b.index)
    e_pct = a.reindex(idx, fill_value=0.0)
    a_pct = b.reindex(idx, fill_value=0.0)
    term = (a_pct - e_pct) * np.log((a_pct + eps) / (e_pct + eps))
    return float(term.sum())


def csi_report(X_train: pd.DataFrame, X_oot: pd.DataFrame) -> pd.Series:
    """全部 WOE 特征的 CSI，按漂移强度降序（监控报表一行调用）。"""
    out = {c: csi(X_train[c], X_oot[c]) for c in X_train.columns}
    return pd.Series(out).sort_values(ascending=False).round(4)