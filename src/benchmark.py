"""M6 生产代码：模型基准对比（XGBoost vs Logistic）。

业务：回答"评分卡够不够用"。用与 Logistic 完全相同的特征集训练 XGBoost，
双方都只在 OOT 上打分，以 OOT AUC 为唯一对比标准（防过拟合/防 look-ahead）。

用法
----
    xgb = make_xgboost()
    table = compare_auc(xgb, X_train, y_train, X_oot, y_oot)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier


class BenchmarkModels:
    """持有基准模型并产出 OOT AUC 对比表。

    models 是 {名字: 模型} 字典，每个模型必须暴露 predict_proba(X)->(n,) 违约概率。
    """

    def __init__(self, models: dict[str, object]):
        if not models:
            raise ValueError('models 不能为空')
        self.models = models

    @staticmethod
    def make_xgboost(n_estimators: int = 200, max_depth: int = 3,
                     learning_rate: float = 0.1, random_state: int = 42) -> XGBClassifier:
        return XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            eval_metric='logloss',
            random_state=random_state,
            n_jobs=-1,
        )

    @staticmethod
    def _proba_positive(model, X) -> np.ndarray:
        """统一取违约概率：兼容 predict_proba 返回 (n,) 或 (n,2) 的模型。"""
        p = np.asarray(model.predict_proba(X), dtype=float)
        return p[:, 1] if p.ndim == 2 else p

    def fit_on(self, X: pd.DataFrame, y) -> 'BenchmarkModels':
        """全部模型都在同一份 train 上 fit（红线①）。"""
        for name, model in self.models.items():
            model.fit(X, y)
        return self

    def auc_table(self, X_train: pd.DataFrame, y_train,
                  X_oot: pd.DataFrame, y_oot) -> pd.DataFrame:
        """train/oot AUC 对比表，OOT 只 predict（红线②）。"""
        rows = []
        for name, model in self.models.items():
            p_tr = self._proba_positive(model, X_train)
            p_oot = self._proba_positive(model, X_oot)
            rows.append({
                'model': name,
                'train_AUC': round(float(roc_auc_score(y_train, p_tr)), 4),
                'oot_AUC': round(float(roc_auc_score(y_oot, p_oot)), 4),
            })
        return pd.DataFrame(rows)

    def recommend(self, table: pd.DataFrame) -> str:
        """按 M6.1 决策表给出结论（只依据 OOT AUC）。"""
        if len(table) < 2:
            return '至少需要两个模型才能对比'
        logit_oot = table.loc[table['model'] == 'Logistic', 'oot_AUC'].iloc[0]
        xgb_oot = table.loc[table['model'] == 'XGBoost', 'oot_AUC'].iloc[0]
        gap = xgb_oot - logit_oot
        if gap <= 0.01:
            return f'XGB 仅高 {gap:.3f}：评分卡够用，维持可解释模型'
        if gap <= 0.05:
            return f'XGB 高 {gap:.3f}：存在非线性信号，可增强评分卡'
        return f'XGB 高 {gap:.3f}：需警惕复杂度/泄露，暂不采用'