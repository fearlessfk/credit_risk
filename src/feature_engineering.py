from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def bin_numeric(df: pd.DataFrame, col: str, q: int = 5,
                target: str = 'Default') -> pd.DataFrame:
    """等频分箱（Equal Frequency）：把连续变量按样本量均分 q 箱，
    返回每箱的样本数和违约率（WOE 的雏形）。

    参数
    ----
    df : 清洗后的 DataFrame
    col : 要分箱的连续列名
    q : 箱数，通常 5~10
    target : 目标变量列名（0/1）

    返回
    ----
    DataFrame：每箱的 count / default_rate / 区间边界
    """
    bins = pd.qcut(df[col], q=q, duplicates='drop')
    table = df.groupby(bins, observed=True)[target].agg(['count', 'mean'])
    table.columns = ['count', 'default_rate']
    return table.round(4)


class WOEBinner:
    """WOE 分箱器（fit/transform 模式）：只在 train 上学习，套用到 OOT/新数据。

    用法
    ----
        binner = WOEBinner(q=5)
        binner.fit(train, 'fico_n', 'Default')          # 只学一次（train！）
        train['fico_woe'] = binner.transform(train, 'fico_n')
        oot['fico_woe']   = binner.transform(oot, 'fico_n')   # 复用同一边界+WOE
    """

    def __init__(self, q: int = 10):
        self.q = q
        self.edges_: np.ndarray | None = None    # 分箱边界（fit 后才有）
        self.woe_map_ = None                      # 箱 -> WOE 值（fit 后才有）
        self.missing_woe_: float | None = None    # 缺失值专属 WOE
        self.table_: pd.DataFrame | None = None   # 分箱诊断表（count/WOE/IV）
        self.iv_: float | None = None             # 总 IV

    def fit(self, df: pd.DataFrame, col: str, target: str = 'Default') -> 'WOEBinner':
        """只从 df（必须是 train）学习分箱边界和 WOE。"""
        bins, edges = pd.qcut(df[col], q=self.q, duplicates='drop', retbins=True)
        g = df.groupby(bins, observed=True)[target].agg(['sum', 'count'])

        good = g['count'] - g['sum']
        bad = g['sum']
        good_pct = good / good.sum()
        bad_pct = bad / bad.sum()
        with np.errstate(divide='ignore'):            # 防 log(0) 报警
            woe = np.log(good_pct / bad_pct)

        table = pd.DataFrame({
            'count': g['count'],
            'default_rate': bad / g['count'],
            'good_pct': good_pct,
            'bad_pct': bad_pct,
            'woe': woe,
            'iv': (good_pct - bad_pct) * woe,
        })
        self.edges_ = edges
        self.woe_map_ = table['woe']

        missing = df[col].isna()
        if missing.any():
            missing_good = ((df[target] == 0) & missing).sum()
            missing_bad = ((df[target] == 1) & missing).sum()
            # continuity correction 防止 missing bin 只有 Good 或只有 Bad 时出现 inf。
            good_total = good.sum() + 1.0
            bad_total = bad.sum() + 1.0
            with np.errstate(divide='ignore', invalid='ignore'):
                self.missing_woe_ = float(
                    np.log(
                        ((missing_good + 0.5) / good_total)
                        / ((missing_bad + 0.5) / bad_total)
                    )
                )
        else:
            self.missing_woe_ = None

        self.table_ = table
        self.iv_ = float(table['iv'].sum())
        return self

    def transform(self, df: pd.DataFrame, col: str) -> pd.Series:
        """用已学到的边界+WOE 转换任意数据（train/OOT/新数据）。

        边界外处理（生产兜底，与 CategoryWOEBinner 的未见类别同理念）：
        低于最小边界 -> 首箱 WOE；高于最大边界 -> 末箱 WOE（clip）。
        缺失值必须已有 missing bin，否则报错。
        """
        if self.edges_ is None:
            raise RuntimeError('请先调用 fit() 学习分箱参数')

        raw = df[col]
        # 非缺失且超出训练边界的值：clip 到最近边界，而不是报错。
        lo, hi = self.edges_[0], self.edges_[-1]
        clipped = raw.clip(lower=lo, upper=hi)
        n_oob = int((((raw < lo) | (raw > hi)) & raw.notna()).sum())
        if n_oob:
            logger.warning('WOE[%s] 有 %d 个值超出训练边界，已 clip 到首/末箱', col, n_oob)

        mapped = pd.cut(clipped, bins=self.edges_, include_lowest=True).map(
            self.woe_map_
        ).astype(float)

        missing = raw.isna()
        if missing.any():
            if self.missing_woe_ is None:
                raise ValueError(f'{col} 在 transform 中出现缺失，但 fit 数据没有缺失 bin')
            mapped.loc[missing] = self.missing_woe_

        unmapped = mapped.isna() & raw.notna()
        if unmapped.any():
            raise ValueError(f'{col} 有 {unmapped.sum()} 个非缺失值未落入训练分箱边界')

        return mapped


class CategoryWOEBinner:
    """分类特征 WOE 编码（M5.5 生产版）。

    与数值 WOEBinner 的区别：箱 = 类别，而不是数值区间。
    生产要点：
    - 低频类别合并到 OTHER，避免小样本 WOE 噪声；
    - 缺失值单独 missing bin（不丢不打标，与数值版一致）；
    - transform 时未见过的新类别落到 OTHER，生产不崩溃。
    """

    _MISSING = '__MISSING__'

    def __init__(self, min_samples: int = 1000, others_label: str = 'OTHER'):
        self.min_samples = min_samples
        self.others_label = others_label
        self.woe_map_: pd.Series | None = None       # 类别 -> WOE（含 OTHER / missing）
        self.missing_woe_: float | None = None
        self.others_woe_: float | None = None
        self.table_: pd.DataFrame | None = None
        self.iv_: float | None = None
        self.merged_categories_: list = []           # 被合并到 OTHER 的低频类别

    def fit(self, df: pd.DataFrame, col: str, target: str = 'Default') -> 'CategoryWOEBinner':
        raw = df[col].fillna(self._MISSING)          # 缺失先占位，算完 WOE 再拆出来
        counts = raw.value_counts()

        # ① 低频类别合并到 OTHER（缺失组除外）
        small = [c for c in counts[counts < self.min_samples].index if c != self._MISSING]
        self.merged_categories_ = list(small)
        raw = raw.replace(small, self.others_label)

        # 每类 good/bad
        g = pd.DataFrame({'cat': raw, 'y': df[target].astype(int)})
        agg = g.groupby('cat')['y'].agg(['sum', 'count'])
        good = agg['count'] - agg['sum']
        bad = agg['sum']
        good_pct = good / good.sum()
        bad_pct = bad / bad.sum()
        with np.errstate(divide='ignore', invalid='ignore'):
            woe = np.log(good_pct / bad_pct)

        table = pd.DataFrame({
            'count': agg['count'],
            'good': good,
            'bad': bad,
            'good_pct': good_pct,
            'bad_pct': bad_pct,
            'woe': woe,
            'iv': (good_pct - bad_pct) * woe,
        })

        self.woe_map_ = table['woe']
        self.table_ = table
        self.iv_ = float(table['iv'].sum())
        self.missing_woe_ = (
            float(table['woe'][self._MISSING]) if self._MISSING in table.index else None
        )
        self.others_woe_ = float(table['woe'].get(self.others_label, 0.0))
        return self

    def transform(self, df: pd.DataFrame, col: str) -> pd.Series:
        """类别 -> WOE；缺失 -> missing bin；未见新类别 -> OTHER bin。"""
        if self.woe_map_ is None:
            raise RuntimeError('请先调用 fit() 学习类别 WOE')

        raw = df[col].fillna(self._MISSING)
        mapped = raw.map(self.woe_map_)
        # ② 未见过的新类别（训练集没有）→ OTHER，生产不崩
        unknown = mapped.isna()
        if unknown.any():
            mapped.loc[unknown] = self.others_woe_
        return mapped.astype(float)


def calc_iv(df: pd.DataFrame, col: str, target: str = 'Default',
            q: int = 10) -> float:
    """快速 IV 筛查（诊断用）。IV 解读：<0.02 无预测力 / 0.1~0.3 中等 / >0.5 可疑查泄露。"""
    return WOEBinner(q=q).fit(df, col, target).iv_


def calc_vif(X: pd.DataFrame) -> pd.Series:
    """计算每个特征的 VIF（方差膨胀因子，Variance Inflation Factor）。

    VIF = 1 / (1 - R^2_j)，R^2_j 用其他所有特征预测特征 j 的 R²。
    解读：>10 严重共线性（必须处理）/ >5 需关注 / 接近 1 无共线性。

    注意：WOE 转换后可能含 NaN（缺失特征），VIF 前必须 dropna。
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    X_clean = X.dropna()
    return pd.Series(
        [variance_inflation_factor(X_clean.values, i) for i in range(X_clean.shape[1])],
        index=X_clean.columns,
    )


def select_features_by_vif(X: pd.DataFrame, threshold: float = 10.0,
                           verbose: bool = True) -> list[str]:
    """迭代剔除 VIF 最高的特征，直到全部 < threshold（多重共线性处理）。

    每次剔除后必须重算 VIF：删除一个特征后，剩余特征间的相关性网络会变化。
    返回保留的特征名列表。
    """
    remaining = list(X.columns)
    while True:
        vif = calc_vif(X[remaining])
        max_vif = vif.max()
        if max_vif < threshold:
            break
        drop_col = vif.idxmax()
        remaining.remove(drop_col)
        if verbose:
            print(f'剔除 {drop_col} (VIF={max_vif:.2f})')
    return remaining
