"""M6 生产代码：Champion / Challenger 框架（SR 11-7 "effective challenge"）。

业务（监管语言）
----------------
- Champion（守擂方）= Logistic 评分卡：可解释、监管友好、审批/定价直接消费。
- Challenger（挑战方）= XGBoost：性能上限探针（performance ceiling probe），
  回答"线性评分卡离机器学习上限还差多少"。
- Materiality threshold（重要性阈值）：challenger 领先 ≤1pt → 评分卡够用；
  1~5pt → 存在非线性信号，可增强评分卡；>5pt → 警惕复杂度或数据泄露，
  触发升级（escalation）：复核特征工程后再考虑换模型。
- 纪律：同一特征集、OOT 只 predict、只看 OOT AUC——对比才成立。

SR 11-7 要求银行对重要模型维持"有效挑战"（independent challenge）；
本模块把 M6 的对比表按该框架语义化——挑战方不是为了刷分，是为治理服务。

用法
----
    bench = BenchmarkModels({'Logistic': logit, 'XGBoost': xgb}).fit_on(X_train, y_train)
    table = bench.auc_table(X_train, y_train, X_oot, y_oot)
    decision = bench.recommend(table)   # 含 materiality 阈值与升级路径
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from src.validation import _proba_positive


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
    def make_lightgbm(n_estimators: int = 200, max_depth: int = 3,
                      learning_rate: float = 0.1,
                      random_state: int = 42):
        """LightGBM challenger（P2：扩大挑战方阵营，SHAP TreeExplainer 兼容）。

        延迟 import：未安装 lightgbm 时其余功能不受影响。
        """
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, random_state=random_state,
            n_jobs=-1, verbose=-1,
        )

    @staticmethod
    def make_catboost(n_estimators: int = 200, max_depth: int = 3,
                      learning_rate: float = 0.1,
                      random_state: int = 42):
        """CatBoost challenger（P2：第三挑战方， ordinal boosting 风格）。

        延迟 import：未安装 catboost 时其余功能不受影响。
        """
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=n_estimators, depth=max_depth,
            learning_rate=learning_rate, random_state=random_state,
            verbose=False,
        )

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
            p_tr = _proba_positive(model, X_train)
            p_oot = _proba_positive(model, X_oot)
            rows.append({
                'model': name,
                'train_AUC': round(float(roc_auc_score(y_train, p_tr)), 4),
                'oot_AUC': round(float(roc_auc_score(y_oot, p_oot)), 4),
            })
        return pd.DataFrame(rows)

    def recommend(self, table: pd.DataFrame) -> str:
        """Challenger 决策表（SR 11-7 materiality threshold + 升级路径）。

        gap = challenger OOT AUC − champion OOT AUC：
        - ≤0.01：维持 champion（可解释性收益 > 性能损失）
        - ≤0.05：champion 保留，非线性信号回流特征层（增强分箱/交互项）
        - >0.05：触发 escalation——先查泄露/过拟合，复核后才考虑换模型
        """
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