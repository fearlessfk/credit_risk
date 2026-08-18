"""时间切分（单一实现，供所有模块/notebook 复用）。

审查修复 2026-08-18：此前 train/OOT 切分逻辑在 13 个 notebook 里复制了 13 遍，
现在收敛为唯一实现——铁律只有一处定义，才不会被抄错。

两条切分：
1. split_train_oot : 按 issue_d 前 70% train / 后 30% OOT（OOT 全程封存）
2. split_dev_cal   : train 内部再按时间切 dev(建模)/cal(校准)。
   cal 的唯一用途是 recalibration（M8 闭环）——绝不允许用 OOT 校准。
"""

from __future__ import annotations

import pandas as pd


def split_train_oot(df: pd.DataFrame, train_ratio: float = 0.7,
                    time_col: str = 'issue_d') -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """按时间排序后前 train_ratio 为 train、其余为 OOT。

    返回 (train, oot, cutoff_date)。cutoff_date 是 OOT 的第一个时间点，
    报告里必须写出来（时间切分不可复述 = 没做）。
    """
    if not 0 < train_ratio < 1:
        raise ValueError(f'train_ratio 必须在 (0,1)，收到 {train_ratio}')
    if time_col not in df.columns:
        raise ValueError(f'缺少时间列 {time_col}')

    df_sorted = df.sort_values(time_col).reset_index(drop=True)
    split = int(train_ratio * len(df_sorted))
    train = df_sorted.iloc[:split].copy()
    oot = df_sorted.iloc[split:].copy()
    if train.empty or oot.empty:
        raise ValueError('切分后 train/OOT 有一侧为空，检查 train_ratio')
    return train, oot, oot[time_col].iloc[0]


def split_dev_cal(train: pd.DataFrame, dev_ratio: float = 0.8,
                  time_col: str = 'issue_d') -> tuple[pd.DataFrame, pd.DataFrame]:
    """train 内部再按时间切：前 dev_ratio 为 dev（建模），其余为 cal（recalibration 用）。

    cal 必须在时间上晚于 dev、早于 OOT——模拟"上线前最近一段已知违约率的时期"。
    """
    if not 0 < dev_ratio < 1:
        raise ValueError(f'dev_ratio 必须在 (0,1)，收到 {dev_ratio}')
    if time_col not in train.columns:
        raise ValueError(f'缺少时间列 {time_col}')

    tr = train.sort_values(time_col).reset_index(drop=True)
    split = int(dev_ratio * len(tr))
    dev = tr.iloc[:split].copy()
    cal = tr.iloc[split:].copy()
    if dev.empty or cal.empty:
        raise ValueError('切分后 dev/cal 有一侧为空，检查 dev_ratio')
    return dev, cal
