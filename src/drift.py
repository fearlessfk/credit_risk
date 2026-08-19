"""Adversarial Validation（对抗验证）：定位"是哪个特征在漂"。

业务
----
PSI 只回答"分数分布漂了多少"（一个数字）；adversarial validation 回答
"**哪些特征的分布在 train 和 OOT 之间漂了**"（特征级归因）——Kaggle 圈
标准技术，与风控的 population drift 分析合流。

方法
----
1. 构造二分类任务：train 样本标 0，OOT 样本标 1
2. 在合并数据上交叉验证训练分类器（用 WOE 特征，与主模型同一度量衡）
3. 解读：
   - AUC ≈ 0.5 → 两期分布无差异（漂移不来自可观测特征）
   - AUC 越高 → 两期人群越可分 = 漂移越实质
   - |系数| 最大的特征 = 漂移源头（分类器靠它区分两期）
4. 处置：高漂移特征可考虑剔除/重分箱/加 macro 调整，或接受漂移但
   提高校准频率——本项目实测选后者（分数 PSI 0.02，排序未受损）。

用法
----
    res = adversarial_validation(X_train, X_oot)
    print(res['auc'], res['importance'].head())
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score


def adversarial_validation(X_train: pd.DataFrame, X_oot: pd.DataFrame,
                           n_splits: int = 4, seed: int = 42) -> dict:
    """train vs OOT 对抗验证：整体可分性 AUC + 特征级漂移归因。

    返回
    ----
    {
      'auc': 交叉验证 AUC（0.5=无漂移，越高漂移越实质），
      'importance': Series，按 |系数| 排序的特征漂移强度，
      'verdict': 解读文本，
    }
    """
    if list(X_train.columns) != list(X_oot.columns):
        raise ValueError('X_train 与 X_oot 列必须完全一致（同一套 WOE 特征）')

    X = pd.concat([X_train, X_oot], axis=0, ignore_index=True)
    y = np.r_[np.zeros(len(X_train)), np.ones(len(X_oot))]

    clf = LogisticRegression(max_iter=1000, random_state=seed)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    auc = float(cross_val_score(clf, X, y, cv=cv, scoring='roc_auc').mean())

    clf.fit(X, y)
    importance = (pd.Series(np.abs(clf.coef_[0]), index=X.columns)
                  .sort_values(ascending=False))

    if auc < 0.55:
        verdict = '两期分布在可观测特征上无实质差异'
    elif auc < 0.7:
        verdict = '轻度漂移：定位头号特征，评估重分箱或提高校准频率'
    elif auc < 0.9:
        verdict = '中度漂移：头号特征已实质迁移，考虑剔除/重分箱/宏观调整'
    else:
        verdict = '重度漂移：两期人群几乎可完全区分，OOT 结论需谨慎解读'

    return {'auc': round(auc, 4), 'importance': importance, 'verdict': verdict}
