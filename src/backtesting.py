"""Rolling-Origin Backtesting（P1）：按时间逐窗回放，替代单次拟合的点估计。

业务（SR 11-7 outcomes analysis 的实证化）
------------------------------------------
单次 train/OOT 验证只回答"2016-04 这一刀切得好不好"。真实银行每年都
要回答"模型今年还行不行"——rolling-origin：用截至第 Y 年的数据训练，
在第 Y+1 年上验证，窗口逐年前进。产出 KS/AUC/校准缺口的时间序列：

- KS/AUC 逐年走平 → 区分度稳定；
- 校准缺口逐年扩大 → drift 在积累（本项目实测预期：2016 后缺口变大，
  与 M8/M15 的单点结论互相印证，但这里给出**逐年轨迹**）。

与随机 K 折 CV 的区别：信用数据有时序结构，随机折会把未来泄露进训练
（look-ahead）；rolling-origin 是时序数据的正确 CV（面试一句话区分点）。

用法
----
    bt = rolling_origin_eval(df_model, num_feats, cat_feats,
                             first_test_year=2014)   # 2014..2018 共 5 窗
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.feature_engineering import build_woe_features
from src.modeling import LogisticClassifier
from src.validation import ks

logger = logging.getLogger(__name__)


def rolling_origin_eval(df: pd.DataFrame, num_feats: list[str],
                        cat_feats: list[str], first_test_year: int = 2014,
                        last_test_year: int | None = None,
                        target: str = 'Default',
                        time_col: str = 'issue_d',
                        q: int = 5, min_samples_cat: int = 1000) -> pd.DataFrame:
    """逐年滚动回放：train = year <= Y-1（含 Y-1），test = year Y。

    每窗独立重拟合（WOE 边界 + LR），窗口间不共享任何统计量——
    模拟"每年重建模型"的真实生产节奏。

    返回列：test_year / train_n / test_n / train_end_year /
            ks / auc / pred_rate / actual_rate / gap
    """
    if time_col not in df.columns:
        raise ValueError(f'缺少时间列 {time_col}')
    if target not in df.columns:
        raise ValueError(f'缺少目标列 {target}')

    year = pd.to_datetime(df[time_col]).dt.year
    if last_test_year is None:
        last_test_year = int(year.max())
    if first_test_year > last_test_year:
        raise ValueError('first_test_year 不能大于 last_test_year')

    rows = []
    for ty in range(first_test_year, last_test_year + 1):
        train = df[year <= ty - 1]
        test = df[year == ty]
        if len(train) < 1000 or len(test) < 200 or test[target].nunique() < 2:
            logger.warning('窗口 %d 样本不足（train=%d, test=%d），跳过',
                           ty, len(train), len(test))
            continue

        # 每窗独立 fit（WOE 只用本窗 train）
        (X_tr, X_te), _ = build_woe_features(
            train, [train, test], num_feats, cat_feats,
            q=q, min_samples_cat=min_samples_cat, target=target)
        y_tr = train[target].astype(int)
        y_te = test[target].astype(int)

        clf = LogisticClassifier().fit(X_tr, y_tr)
        p_te = clf.predict_proba(X_te)

        row = {
            'test_year': ty,
            'train_end_year': ty - 1,
            'train_n': len(train),
            'test_n': len(test),
            'ks': round(ks(y_te.to_numpy(), p_te), 4),
            'auc': round(float(roc_auc_score(y_te, p_te)), 4),
            'pred_rate': round(float(p_te.mean()), 4),
            'actual_rate': round(float(y_te.mean()), 4),
        }
        row['gap'] = round(row['actual_rate'] - row['pred_rate'], 4)
        rows.append(row)
        logger.info('窗口 %d: KS=%.4f AUC=%.4f gap=%+.4f (n=%d)',
                    ty, row['ks'], row['auc'], row['gap'], len(test))

    if not rows:
        raise ValueError('没有可用的时间窗口，检查 first_test_year 与数据范围')
    return pd.DataFrame(rows)
