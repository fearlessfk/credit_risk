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

    monotonic=True 时（评分卡行业惯例）：分箱后 WOE 非单调则迭代合并
    |ΔWOE| 最小的相邻箱，直到单调（业务可解释）或只剩 2 箱。
    fit 后可用 is_monotonic_ 检查；monotonic=False（默认）保持纯等频行为。

    监管参数（P1，2026-08-19）：
    - woe_clip：WOE 封顶（默认 3.0，监管惯例 |WOE|<=3，防单箱极端分数）
    - breaks：专家调箱边界（内边界列表，等价 scorecardpy::woebin_adj 的
      breaks_adj）。提供时优先于 qcut——专家干预必须留痕：调用方应把
      手工边界和业务理由记录在 config/开发文档里（conceptual soundness 的人证）。
    """

    def __init__(self, q: int = 10, monotonic: bool = False,
                 woe_clip: float | None = 3.0, breaks: list[float] | None = None):
        self.q = q
        self.monotonic = monotonic
        self.woe_clip = woe_clip
        self.breaks = breaks
        self.edges_: np.ndarray | None = None    # 分箱边界（fit 后才有）
        self.woe_map_ = None                      # 箱 -> WOE 值（fit 后才有）
        self.missing_woe_: float | None = None    # 缺失值专属 WOE
        self.table_: pd.DataFrame | None = None   # 分箱诊断表（count/WOE/IV）
        self.iv_: float | None = None             # 总 IV
        self.is_monotonic_: bool | None = None    # WOE 是否单调（fit 后才有）

    @staticmethod
    def _woe_from_counts(good: np.ndarray, bad: np.ndarray) -> np.ndarray:
        good_pct = good / good.sum()
        bad_pct = bad / bad.sum()
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.log(good_pct / bad_pct)

    @classmethod
    def _merge_to_monotonic(cls, edges: np.ndarray, good: np.ndarray,
                            bad: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """迭代合并 |ΔWOE| 最小的相邻箱，直到 WOE 单调或只剩 2 箱。"""
        tol = 1e-12
        while len(good) > 2:
            w = cls._woe_from_counts(good, bad)
            d = np.diff(w)
            if (d >= -tol).all() or (d <= tol).all():
                break
            i = int(np.argmin(np.abs(d)))          # 差异最小的相邻对
            good[i] += good[i + 1]
            bad[i] += bad[i + 1]
            good = np.delete(good, i + 1)
            bad = np.delete(bad, i + 1)
            edges = np.delete(edges, i + 1)        # 去掉被合并箱的内边界
        return edges, good, bad

    def fit(self, df: pd.DataFrame, col: str, target: str = 'Default') -> 'WOEBinner':
        """只从 df（必须是 train）学习分箱边界和 WOE。

        breaks 提供时用专家边界（自动补 ±inf），否则等频 qcut。
        """
        if self.breaks is not None:
            if len(self.breaks) < 1:
                raise ValueError('breaks 至少要 1 个内边界')
            edges = np.array([-np.inf] + sorted(float(b) for b in self.breaks) + [np.inf])
            bins = pd.cut(df[col], bins=edges)
        else:
            bins, edges = pd.qcut(df[col], q=self.q, duplicates='drop', retbins=True)
            edges = np.asarray(edges, dtype=float)
            edges[0], edges[-1] = -np.inf, np.inf   # 与专家边界同口径：越界交给 transform clip
        g = df.groupby(bins, observed=True)[target].agg(['sum', 'count'])

        good = (g['count'] - g['sum']).to_numpy(dtype=float)
        bad = g['sum'].to_numpy(dtype=float)
        edges = np.asarray(edges, dtype=float)

        if self.monotonic:
            edges, good, bad = self._merge_to_monotonic(edges, good, bad)

        good_pct = good / good.sum()
        bad_pct = bad / bad.sum()
        with np.errstate(divide='ignore', invalid='ignore'):
            woe = np.log(good_pct / bad_pct)
        if self.woe_clip is not None:
            woe = np.clip(woe, -self.woe_clip, self.woe_clip)   # 监管惯例 |WOE|<=3

        intervals = pd.IntervalIndex.from_breaks(edges, closed='right')
        table = pd.DataFrame({
            'count': (good + bad),
            'default_rate': bad / (good + bad),
            'good_pct': good_pct,
            'bad_pct': bad_pct,
            'woe': woe,
            'iv': (good_pct - bad_pct) * woe,
        }, index=intervals)

        self.edges_ = edges
        # woe_map_ 用整数箱号索引（0..n-1），transform 经 cat.codes 映射——
        # 避免区间对象哈希/闭端不一致导致的错配（修复记录 2026-08-18）。
        self.woe_map_ = pd.Series(woe, index=pd.RangeIndex(len(woe)))
        d = np.diff(woe)
        self.is_monotonic_ = bool((d >= -1e-12).all() or (d <= 1e-12).all())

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
        缺失值 -> missing bin 的 WOE；若 fit 时没见过缺失（missing_woe_
        为 None），则赋中性 WOE=0（人群平均风险）并打 warning——生产
        打分不崩溃，缺失兜底是刚需（修复记录 2026-08-18：dev/cal 切片
        实测触发过旧版的硬报错）。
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

        codes = pd.cut(clipped, bins=self.edges_,
                       include_lowest=True).cat.codes.to_numpy()
        mapped = pd.Series(codes, index=raw.index).map(self.woe_map_).astype(float)

        missing = raw.isna()
        if missing.any():
            if self.missing_woe_ is None:
                logger.warning(
                    'WOE[%s] transform 出现 %d 个缺失，但 fit 数据无缺失 bin，'
                    '已赋中性 WOE=0（人群平均风险）', col, int(missing.sum()))
                mapped.loc[missing] = 0.0
            else:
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
    """快速 IV 筛查（诊断用）。IV 解读：<0.02 无预测力 / 0.1~0.3 中等 / >0.5 可疑查泄露。

    用法：calc_iv(train_df, 'fico_n', 'Default', q=5)
    注意：只传 train（WOE/IV 依赖 Default 标签，禁止用全量数据算——M3 修复记录 2026-08-18）。
    """
    return WOEBinner(q=q).fit(df, col, target).iv_


def build_woe_features(base: pd.DataFrame, apply_to: list[pd.DataFrame],
                       num_feats: list[str], cat_feats: list[str],
                       q: int = 5, min_samples_cat: int = 1000,
                       target: str = 'Default',
                       monotonic: bool = False) -> tuple[list[pd.DataFrame], dict]:
    """统一的 WOE 特征构建（消灭 13 个 notebook 的复制粘贴，修复记录 2026-08-18）。

    铁律：只在 base（必须是 train 或 dev）上 fit，再套用到 apply_to 里的
    任意数据（train/OOT/新数据）。返回 (转换后的矩阵列表, {特征: binner})。
    binner 字典留给生产持久化（pickle），是新数据打分的唯一依赖。

    参数
    ----
    base : fit 用数据（含 target 列）
    apply_to : 需要 transform 的数据列表（通常包含 base 自身）
    num_feats / cat_feats : 数值/分类特征列名
    monotonic : 数值特征是否强制 WOE 单调
    """
    binners: dict = {}
    for c in num_feats:
        b = WOEBinner(q=q, monotonic=monotonic).fit(base, c, target)
        binners[c] = b
    for c in cat_feats:
        binners[c] = CategoryWOEBinner(min_samples=min_samples_cat).fit(base, c, target)

    outs = []
    for df in apply_to:
        X = pd.DataFrame(index=df.index)
        for c in num_feats + cat_feats:
            X[c] = binners[c].transform(df, c)
        outs.append(X)
    return outs, binners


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
