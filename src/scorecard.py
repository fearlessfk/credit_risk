"""M5 生产代码：评分卡映射。

把 Logistic 的 log-odds 线性映射到业务分数：
    Score = A - B * z
约定：分数越高 -> Good/Bad odds 越高 -> 违约风险越低。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class Scorecard:
    """评分卡：持有 β 与业务旋钮，输出总分与分项贡献。"""

    def __init__(self, base_score: float = 600.0, base_odds: float = 50.0,
                 pdo: float = 20.0):
        if base_score <= 0:
            raise ValueError(f'base_score 必须为正，收到 {base_score}')
        if base_odds <= 0:
            raise ValueError(f'base_odds 必须为正，收到 {base_odds}')
        if pdo <= 0:
            raise ValueError(f'pdo 必须为正，收到 {pdo}')

        self.base_score = base_score
        self.base_odds = base_odds
        self.pdo = pdo
        # odds 翻倍 -> ln(2)；每单位 log-odds 对应的分数步长
        self.B = pdo / np.log(2)
        # 基准点回代：Good/Bad = base_odds 时 z = -ln(base_odds)，分数应为 base_score
        # base_score = A - B*(-ln(base_odds)) => A = base_score - B*ln(base_odds)
        self.A = base_score - self.B * np.log(base_odds)

        self.intercept_: float | None = None
        self.feature_names_: list[str] = []
        self.betas_: np.ndarray | None = None

    def fit(self, beta, feature_names: list[str]) -> 'Scorecard':
        """beta[0] 是截距，beta[1:] 对应 feature_names。"""
        beta_arr = np.asarray(beta, dtype=float)
        if beta_arr.ndim != 1:
            raise ValueError('beta 必须是一维数组（截距 + 各特征系数）')
        if len(beta_arr) != len(feature_names) + 1:
            raise ValueError(
                f'beta 长度 {len(beta_arr)} 应等于特征数 {len(feature_names)} + 1（截距）'
            )

        self.intercept_ = float(beta_arr[0])
        self.feature_names_ = list(feature_names)
        self.betas_ = beta_arr[1:]
        return self

    def _require_fitted(self) -> None:
        if self.betas_ is None:
            raise RuntimeError('请先调用 fit(beta, feature_names) 载入模型系数')

    def _as_matrix(self, X) -> np.ndarray:
        """统一输入校验：先保证已 fitted，再查维度/列数/列名顺序。"""
        self._require_fitted()
        if isinstance(X, pd.DataFrame):
            if list(X.columns) != self.feature_names_:
                raise ValueError(
                    f'X 的列名/顺序必须与 fit 时的 feature_names_ 完全一致：'
                    f'{self.feature_names_}，收到 {list(X.columns)}'
                )
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2:
            raise ValueError(f'X 必须是二维数组，收到 {X_arr.ndim} 维')
        if X_arr.shape[1] != len(self.feature_names_):
            raise ValueError(
                f'X 列数 {X_arr.shape[1]} 应等于特征数 {len(self.feature_names_)}'
            )
        return X_arr

    def score(self, X) -> np.ndarray:
        """总分 Score = A - B*z。"""
        z = self.log_odds(X)
        return self.A - self.B * z

    def log_odds(self, X) -> np.ndarray:
        """z = β0 + Σ β_j x_j。"""
        X_arr = self._as_matrix(X)
        return self.intercept_ + X_arr @ self.betas_

    def score_components(self, X) -> pd.DataFrame:
        """把总分拆成 截距分 + 各特征分 的 DataFrame，行索引与 X 对齐（不擦除）。"""
        X_arr = self._as_matrix(X)

        index = X.index if isinstance(X, pd.DataFrame) else pd.RangeIndex(len(X_arr))
        comp = pd.DataFrame(index=index)
        for j, feat in enumerate(self.feature_names_):
            comp[feat] = -self.B * self.betas_[j] * X_arr[:, j]
        comp['intercept'] = self.A - self.B * self.intercept_
        comp['total'] = comp.sum(axis=1)
        return comp


# ---------------- M10: 截断点（Cutoff）策略 ----------------

def score_band_table(scores, y, width: float = 20.0, lo: float = 450.0,
                     hi: float = 850.0) -> pd.DataFrame:
    """分数分档表：每 width 分一档，量化通过率 vs 坏账率权衡（M10）。

    返回列：band / n / bad_rate / cum_pass_rate / cum_bad_rate
    - cum_pass_rate = 分数 >= 本档下限的申请占比（业务量）
    - cum_bad_rate  = 这些人里违约占比（风险）

    银行看这张表定 cutoff：安全就上移，冲量就下移。
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(s) != len(y):
        raise ValueError(f'scores 长度 {len(s)} 与 y 长度 {len(y)} 不一致')
    if set(np.unique(y)).issubset({0, 1}) is False:
        raise ValueError('y 只能是 0/1（违约=1）')

    rows = []
    for high in np.arange(lo + width, hi + width + 1e-9, width):
        low = high - width
        mask = (s >= low) & (s < high)
        n = int(mask.sum())
        if n == 0:
            continue
        bad = int(y[mask].sum())
        cum_mask = s >= low
        cum_n = int(cum_mask.sum())
        cum_bad = int(y[cum_mask].sum())
        rows.append({
            'band': f'[{low:g},{high:g})',
            'n': n,
            'bad_rate': round(bad / n, 4),
            'cum_pass_rate': round(cum_n / len(y), 4),
            'cum_bad_rate': round(cum_bad / cum_n, 4) if cum_n else 0.0,
        })
    return pd.DataFrame(rows)


def cutoff_curve(scores, y, thresholds) -> pd.DataFrame:
    """阈值扫描：每个 cutoff 的通过率 / 坏账率（画权衡曲线的数据）。"""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(s) != len(y):
        raise ValueError('scores 与 y 长度不一致')
    rows = []
    for t in thresholds:
        mask = s >= t
        n = int(mask.sum())
        rows.append({
            'cutoff': float(t),
            'pass_rate': round(n / len(s), 4),
            'bad_rate': round(float(y[mask].mean()), 4) if n else 0.0,
        })
    return pd.DataFrame(rows)


def classify_scores(scores, reject_cut: float, accept_cut: float) -> np.ndarray:
    """三档审批分类（M10 生产版）。

    返回字符串数组：'Reject' / 'Review' / 'Accept'
    - score < reject_cut  → Reject（自动拒）
    - reject_cut <= score < accept_cut → Review（人工审核）
    - score >= accept_cut → Accept（自动批）

    必须 reject_cut <= accept_cut。
    """
    if reject_cut > accept_cut:
        raise ValueError(f'reject_cut {reject_cut} 不能大于 accept_cut {accept_cut}')
    s = np.asarray(scores, dtype=float)
    out = np.where(s < reject_cut, 'Reject', np.where(s >= accept_cut, 'Accept', 'Review'))
    return out