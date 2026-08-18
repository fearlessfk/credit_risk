import numpy as np
import pandas as pd


def missing_rate(df: pd.DataFrame) -> pd.Series:
    """每列缺失率（Missing Rate）：isnull 后取均值，范围 0~1。"""
    return df.isnull().mean()


def unique_count(df: pd.DataFrame) -> pd.Series:
    """每列唯一值数（Unique Count）：dropna=False 把 NaN 也计为一种取值，
    体检时能一眼看出哪列有缺失。"""
    return df.nunique(dropna=False)


def top1_concentration(df: pd.DataFrame) -> pd.Series:
    """每列最高频值的占比（Top-1 Concentration）：越接近 1 = 越像零方差退化特征。"""

    def top1(col: pd.Series) -> float:
        non_null = col.dropna()
        if non_null.empty:
            return np.nan  # 整列全空 -> 无法计算，返回 NaN
        return non_null.value_counts(normalize=True).iloc[0]

    return df.apply(top1)


def hidden_missing_scan(df: pd.DataFrame, suspicious: list[str]) -> pd.Series:
    """统计每列隐藏缺失（Hidden Missing）个数：'NI'/'n/a' 等伪装值，只扫文字列。"""
    text_cols = df.select_dtypes(include='object').columns
    return df.loc[:, text_cols].isin(suspicious).sum()


def missing_vs_target(df: pd.DataFrame, cols: list[str],
                      target: str = 'Default') -> pd.DataFrame:
    """EDA 补全：每列在 好(target=0)/坏(target=1) 两组里的缺失率对比。

    业务：若某列在坏客户组缺失率显著更高，说明"缺失本身是风险信号"
    （MNAR 证据），应保留 missing bin 而不是填充。
    返回列：missing_rate_good / missing_rate_bad / gap（坏-好）。
    """
    for c in cols:
        if c not in df.columns:
            raise ValueError(f'缺少列 {c}')
    if target not in df.columns:
        raise ValueError(f'缺少目标列 {target}')

    good = df[df[target] == 0]
    bad = df[df[target] == 1]
    return pd.DataFrame({
        'missing_rate_good': good[cols].isna().mean().round(4),
        'missing_rate_bad': bad[cols].isna().mean().round(4),
    }).assign(gap=lambda t: (t['missing_rate_bad'] - t['missing_rate_good']).round(4))


class DataQualityProfiler:
    """体检器：把缺失率/唯一值/集中度合成一张报告表。"""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()

    def profile(self) -> pd.DataFrame:
        return pd.DataFrame({
            'missing_rate': missing_rate(self.df),
            'unique_count': unique_count(self.df),
            'top1_concentration': top1_concentration(self.df),
        })

    def summary(self) -> pd.DataFrame:
        report = self.profile()
        # 小比例缺失不能被四舍五入成 0，报告显示不应掩盖数据问题。
        report['missing_rate'] = report['missing_rate'].round(6)
        report['top1_concentration'] = report['top1_concentration'].round(6)
        return report
