import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (WOEBinner, CategoryWOEBinner, bin_numeric,
                                     calc_iv, calc_vif, select_features_by_vif)


def _make_df(n: int = 2000) -> pd.DataFrame:
    """构造"fico 越高违约越少"的合成数据，保证 IV > 0。"""
    rng = np.random.default_rng(42)
    fico = rng.uniform(600, 850, n)
    p = 0.8 - (fico - 600) / 250 * 0.6          # 违约概率随 fico 线性下降
    y = (rng.uniform(0, 1, n) < p).astype(int)
    return pd.DataFrame({'fico_n': fico, 'Default': y})


def test_bin_numeric_returns_count_and_rate():
    df = _make_df()
    t = bin_numeric(df, 'fico_n', q=5)
    assert list(t.columns) == ['count', 'default_rate']
    assert t['count'].sum() == len(df)


def test_woebinner_fit_sets_attributes():
    df = _make_df()
    b = WOEBinner(q=5).fit(df, 'fico_n')
    assert b.edges_ is not None
    assert b.iv_ is not None and b.iv_ > 0


def test_woebinner_transform_is_float():
    df = _make_df()
    b = WOEBinner(q=5).fit(df, 'fico_n')
    out = b.transform(df, 'fico_n')
    assert out.notna().sum() == len(df)
    assert out.dtype == np.float64              # 回归测试：不能是 category


def test_woebinner_transform_keeps_missing_as_a_woe_bin():
    df = _make_df()
    df.loc[0, 'fico_n'] = np.nan

    b = WOEBinner(q=5).fit(df, 'fico_n')
    out = b.transform(df, 'fico_n')

    assert b.missing_woe_ is not None
    assert out.notna().all()                     # 缺失不能污染模型输入
    assert out.iloc[0] == pytest.approx(b.missing_woe_)


def test_woebinner_transform_clips_out_of_bounds_to_first_last_bin():
    # OOT 出现超过训练上下限的值（M6 实测命中 revenue/dti_n）：
    # 不能报错也不能变 NaN，应 clip 到首箱/末箱。
    df = _make_df()
    df.loc[0, 'fico_n'] = df['fico_n'].min() - 999   # 远低于训练下界
    df.loc[1, 'fico_n'] = df['fico_n'].max() + 999   # 远高于训练上界

    b = WOEBinner(q=5).fit(df, 'fico_n')
    out = b.transform(df, 'fico_n')

    assert out.notna().all()                     # 不产生 NaN
    # 超低值 = 首箱 WOE，超高值 = 末箱 WOE
    first_bins = b.table_['woe']                  # 行=箱区间（升序），第一行=首箱
    assert out.iloc[0] == pytest.approx(float(first_bins.iloc[0]))
    assert out.iloc[1] == pytest.approx(float(first_bins.iloc[-1]))


# ---------------- M5.5: 分类特征 WOE ----------------

def _make_category_df(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """构造一个含低频类别 + 缺失的分类特征。"""
    rng = np.random.default_rng(seed)
    cats = rng.choice(['good_cat', 'bad_cat', 'mid_cat', 'rare_1', 'rare_2'],
                      size=n, p=[0.35, 0.25, 0.35, 0.02, 0.03])
    p_bad = pd.Series(cats).map({
        'good_cat': 0.05, 'bad_cat': 0.5, 'mid_cat': 0.2,
        'rare_1': 0.2, 'rare_2': 0.2,
    }).to_numpy()
    y = (rng.uniform(0, 1, n) < p_bad).astype(int)
    df = pd.DataFrame({'cat': cats, 'Default': y})
    df.loc[0, 'cat'] = np.nan
    return df


def test_category_woe_fit_builds_map():
    df = _make_category_df()
    b = CategoryWOEBinner(min_samples=200).fit(df, 'cat')
    assert b.iv_ is not None and b.iv_ > 0.01       # good_cat vs bad_cat 分离 -> IV>0
    assert 'rare_1' in b.merged_categories_          # 低频被合并
    assert b.others_woe_ is not None
    assert b.missing_woe_ is not None                # 缺失单独 bin


def test_category_woe_transform_maps_missing_to_bin():
    df = _make_category_df()
    b = CategoryWOEBinner(min_samples=200).fit(df, 'cat')
    out = b.transform(df, 'cat')
    assert out.notna().all()                         # 无 NaN 污染模型
    assert out.iloc[0] == pytest.approx(b.missing_woe_)   # 缺失 -> missing bin


def test_category_woe_transform_unknown_category_falls_to_other():
    df = _make_category_df()
    b = CategoryWOEBinner(min_samples=200).fit(df, 'cat')

    new = pd.DataFrame({'cat': ['brand_new_cat']})   # 训练集没见过的类别
    out = b.transform(new, 'cat')
    assert out.iloc[0] == pytest.approx(b.others_woe_)   # 落到 OTHER，不崩


def test_category_woe_transform_low_freq_falls_to_other():
    df = _make_category_df()
    b = CategoryWOEBinner(min_samples=200).fit(df, 'cat')
    out = b.transform(df, 'cat')
    rare_mask = df['cat'].isin(['rare_1', 'rare_2'])
    assert np.allclose(out[rare_mask].to_numpy(), b.others_woe_)  # 低频合并进 OTHER


def test_category_woe_transform_before_fit_raises():
    df = _make_category_df()
    with pytest.raises(RuntimeError):
        CategoryWOEBinner().transform(df, 'cat')


def test_woebinner_transform_before_fit_raises():
    df = _make_df()
    with pytest.raises(RuntimeError):
        WOEBinner(q=5).transform(df, 'fico_n')


def test_calc_iv_zero_information():
    # 每箱好坏各半 → WOE=0 → IV≈0
    df = pd.DataFrame({'f': [1, 1, 2, 2, 3, 3],
                       'Default': [0, 1, 0, 1, 0, 1]})
    assert calc_iv(df, 'f', q=3) == pytest.approx(0.0, abs=1e-6)


def test_calc_iv_positive_when_separated():
    df = _make_df()
    assert calc_iv(df, 'fico_n', q=10) > 0.01


# ---------------- M4: VIF ----------------

def test_calc_vif_no_collinearity():
    rng = np.random.default_rng(7)
    X = pd.DataFrame({c: rng.normal(size=200) for c in ['a', 'b', 'c']})
    assert (calc_vif(X) < 5).all()


def test_calc_vif_drops_nan_rows():
    X = pd.DataFrame({
        'a': [1.0, 2.0, np.nan, 4.0, 5.0],
        'b': [2.0, 4.0, 6.0, 8.0, 10.0],
    })
    vif = calc_vif(X)                        # 内部 dropna，不该报错
    assert len(vif) == 2


def test_select_features_by_vif_removes_twin():
    rng = np.random.default_rng(7)
    x = rng.normal(size=300)
    X = pd.DataFrame({
        'a': x,
        'b': rng.normal(size=300),
        'c': x * 1.001 + rng.normal(size=300) * 1e-9,   # c 是 a 的近亲
    })
    kept = select_features_by_vif(X, threshold=10, verbose=False)
    assert len(kept) == 2                    # 近亲只留一个
    assert 'b' in kept                       # 独立特征一定保留
    assert ('a' in kept) or ('c' in kept)    # a/c 二选一
    assert (calc_vif(X[kept]) < 10).all()    # 剔除后全部合格


def test_select_features_by_vif_no_removal_when_clean():
    rng = np.random.default_rng(7)
    X = pd.DataFrame({c: rng.normal(size=200) for c in ['a', 'b', 'c']})
    assert select_features_by_vif(X, verbose=False) == ['a', 'b', 'c']


# ---------------- M3 修复: WOE 单调性 ----------------

def _make_u_shape_df(n: int = 6000, seed: int = 11) -> pd.DataFrame:
    """构造 U 型违约率（两端高风险）：等频分箱后 WOE 必然非单调。"""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    p = 0.1 + 0.5 * (x - 0.5) ** 2 * 4        # 两端 p→0.6，中间 p→0.1
    y = (rng.uniform(0, 1, n) < p).astype(int)
    return pd.DataFrame({'f': x, 'Default': y})


def test_woebinner_default_keeps_non_monotonic_shape():
    # 默认行为不变：纯等频，U 型数据的 WOE 允许非单调
    df = _make_u_shape_df()
    b = WOEBinner(q=8).fit(df, 'f')
    assert b.is_monotonic_ is False


def test_woebinner_monotonic_merge_produces_monotonic_woe():
    df = _make_u_shape_df()
    b = WOEBinner(q=8, monotonic=True).fit(df, 'f')
    assert b.is_monotonic_ is True
    assert len(b.table_) >= 2                  # 合并到单调或 2 箱为止
    assert b.iv_ > 0                           # 信息量保留（不为零）


def test_woebinner_monotonic_transform_no_nan():
    # 合并后的边界仍能完整 transform（含越界 clip + 缺失 bin）
    df = _make_u_shape_df()
    df.loc[0, 'f'] = np.nan
    df.loc[1, 'f'] = -99.0                     # 低于训练下界
    b = WOEBinner(q=8, monotonic=True).fit(df, 'f')
    out = b.transform(df, 'f')
    assert out.notna().all()
    assert out.iloc[0] == pytest.approx(b.missing_woe_)


def test_woebinner_monotonic_untouched_when_already_monotonic():
    # 本来单调的数据（fico 型）不应触发合并：箱数不变
    df = _make_df()
    b_plain = WOEBinner(q=5).fit(df, 'fico_n')
    b_mono = WOEBinner(q=5, monotonic=True).fit(df, 'fico_n')
    assert b_mono.is_monotonic_ is True
    assert len(b_mono.table_) == len(b_plain.table_)
    assert b_mono.iv_ == pytest.approx(b_plain.iv_, rel=1e-9)


# ---------------- P1: 监管参数（woe_clip / breaks 专家调箱） ----------------

def test_woebinner_clip_caps_extreme_woe():
    # 构造极端分离：低分段 99% 违约、高分段 1% 违约 -> 原始 |WOE| >> 3
    rng = np.random.default_rng(3)
    x = np.r_[rng.uniform(0, 1, 1000), rng.uniform(9, 10, 1000)]
    y = np.r_[(rng.uniform(0, 1, 1000) < 0.99).astype(int),
              (rng.uniform(0, 1, 1000) < 0.01).astype(int)]
    df = pd.DataFrame({'f': x, 'Default': y})

    b_raw = WOEBinner(q=4, woe_clip=None).fit(df, 'f')
    b_clip = WOEBinner(q=4, woe_clip=3.0).fit(df, 'f')
    assert b_raw.table_['woe'].abs().max() > 3.0        # 未封顶时确实极端
    assert b_clip.table_['woe'].abs().max() <= 3.0      # 封顶生效
    assert b_clip.iv_ < b_raw.iv_                        # 封顶轻微降 IV（保守性）


def test_woebinner_breaks_override_expert_binning():
    # 专家调箱：手动给 2 个内边界 -> 恰好 3 箱，边界与指定一致
    df = _make_df()
    b = WOEBinner(breaks=[660, 710]).fit(df, 'fico_n')
    assert len(b.table_) == 3
    inner = [e for e in b.edges_ if np.isfinite(e)]
    assert inner == pytest.approx([660, 710])
    # 越界值（低于 660 很多 / 高于 710 很多）transform 后落首/末箱
    out = b.transform(pd.DataFrame({'fico_n': [400, 850]}), 'fico_n')
    assert out.notna().all()


def test_woebinner_breaks_documented_in_attributes():
    # 干预留痕：fit 后能查到这是专家边界（audit 需要）
    df = _make_df()
    b = WOEBinner(breaks=[660, 710]).fit(df, 'fico_n')
    assert b.breaks == [660, 710]


def test_woebinner_breaks_empty_raises():
    df = _make_df()
    with pytest.raises(ValueError):
        WOEBinner(breaks=[]).fit(df, 'fico_n')
