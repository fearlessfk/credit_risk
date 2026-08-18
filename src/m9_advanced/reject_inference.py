"""M9 进阶：Reject Inference（拒绝推断）——选择偏差修正。

业务背景
----
训练集只含被批准贷款（有 Default 标签），但模型上线后要给全体申请打分。
被拒人群特征分布与批准人群显著不同（真实数据：fico 597 vs 697，dti 1026 vs 18），
只用批准数据建模会系统性低估全体申请人群的违约风险。

本模块用「增强法（Fuzzy Augmentation）」修正：
1. 用批准集训练 PD 模型 M0
2. 用 M0 对被拒样本预测其潜在违约概率 P(Default)
3. 每个被拒样本按该概率拆成两个带权重的伪样本（权重 p 和 1-p），合并批准集
4. 重训得到 M1（纳入被拒人群信息）

局限（面试要点）：增强法只能缓解、不能根治选择偏差——
被拒样本的标签是"推断"的，非真实观测；如果拒绝机制含不可观测成分，偏差仍残留。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.feature_engineering import WOEBinner, CategoryWOEBinner
from src.modeling import LogisticClassifier


def fit_base_model(X_app: pd.DataFrame, y_app, seed: int = 42) -> LogisticClassifier:
    """第 1 步：用批准集训练基础 PD 模型 M0。"""
    return LogisticClassifier(random_state=seed).fit(X_app, y_app)


def infer_rejected_labels(m0: LogisticClassifier, X_rej: pd.DataFrame) -> np.ndarray:
    """第 2 步：用 M0 对被拒样本推断潜在违约概率。"""
    return m0.predict_proba(X_rej)


def augment_approved_with_rejected(X_app: pd.DataFrame, y_app,
                                   X_rej: pd.DataFrame, p_rej: np.ndarray):
    """第 3 步：把被拒样本按概率拆成带权重伪样本，合并批准集。

    返回 (X_aug, y_aug, weight_aug)：
    - 批准样本：原标签，权重 1
    - 被拒样本：复制两份，一份标签 1 权重 p_rej，一份标签 0 权重 1-p_rej
    """
    n = len(X_rej)
    if n == 0:
        return X_app, np.asarray(y_app), np.ones(len(X_app))
    if X_app.shape[1] != X_rej.shape[1]:
        raise ValueError(
            f'批准集列数 {X_app.shape[1]} 与被拒集列数 {X_rej.shape[1]} 不一致，'
            '两边的特征必须完全对齐'
        )

    X_aug = pd.concat([X_app, X_rej, X_rej], axis=0, ignore_index=True)
    y_aug = np.concatenate([np.asarray(y_app), np.ones(n), np.zeros(n)])
    w = np.concatenate([np.ones(len(X_app)), p_rej, 1.0 - p_rej])
    return X_aug, y_aug, w


def fit_inferred_model(X_app, y_app, X_rej, p_rej, seed: int = 42) -> LogisticClassifier:
    """第 4 步：用增强后数据集重训 M1（Reject Inference 后的最终 PD 模型）。"""
    X_aug, y_aug, w = augment_approved_with_rejected(X_app, y_app, X_rej, p_rej)
    return LogisticClassifier(random_state=seed).fit(X_aug, y_aug, sample_weight=w)


def build_aligned_features(approved: pd.DataFrame, rejected: pd.DataFrame,
                           feats_num: list[str], feats_cat: list[str],
                           seed: int = 42):
    """把批准/被拒两表在共同特征上对齐并各自做 WOE 编码。

    设计要点（生产级）：
    - WOE 只用【批准集】fit（WOE 依赖 Default 标签，被拒无标签）
    - 被拒样本的缺失数值特征：中位数填充 + 缺失打标列（如 fico_missing）
      这样缺失本身成为特征，且不破坏 WOE 的 fit 边界
    - 返回 (X_app, X_rej, y_app) 供增强法使用

    前置要求：approved / rejected 已用相同命名对齐列（如 fico_n / dti_n）。
    """
    tr = approved.copy()
    rej = rejected.copy()

    missing_flags: list[str] = []
    for c in feats_num:
        if tr[c].isna().any() == False and rej[c].isna().any():
            flag = f'{c}_missing'
            med = tr[c].median()
            rej[flag] = rej[c].isna().astype(int)
            rej[c] = rej[c].fillna(med)
            tr[flag] = 0
            missing_flags.append(flag)

    X_app = pd.DataFrame()
    X_rej = pd.DataFrame()
    for c in feats_num:
        b = WOEBinner(q=5).fit(tr, c)
        X_app[c] = b.transform(tr, c)
        X_rej[c] = b.transform(rej, c)
    for c in feats_cat:
        b = CategoryWOEBinner(min_samples=1000).fit(tr, c)
        X_app[c] = b.transform(tr, c)
        X_rej[c] = b.transform(rej, c)
    for flag in missing_flags:
        X_app[flag] = tr[flag]
        X_rej[flag] = rej[flag]

    return X_app, X_rej, approved['Default'].astype(int) if 'Default' in approved else None