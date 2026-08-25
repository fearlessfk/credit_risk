"""单笔打分 API（P2）：原始申请 -> WOE -> PD -> 分数 -> 等级 -> 拒贷理由。

设计：核心逻辑是纯函数（不依赖 streamlit/web 框架），Streamlit 只是壳
（scripts/score_app.py）。这样打分链路可以单元测试——生产系统的打分
接口必须是测试覆盖的（模型风险管理红线：实现验证 implementation
verification）。

用法
----
    artifacts = pickle.load(open('output/models/model_artifacts.pkl', 'rb'))
    result = score_one_application(
        {'fico_n': 620, 'dti_n': 25, 'revenue': 45000, 'loan_amnt': 20000,
         'purpose': 'debt_consolidation', 'home_ownership_n': 'RENT',
         'emp_length': '3 years'},
        artifacts)
    result['score'], result['grade'], result['reason_codes']
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.master_scale import assign_grades
from src.reason_codes import generate_reason_codes


def score_one_application(raw: dict, artifacts: dict) -> dict:
    """对一笔原始申请打全链路分。

    参数
    ----
    raw : 原始特征 dict（数值原值 + 分类原文），键 = 训练时特征名
    artifacts : model_artifacts.pkl 的内容
        {'binners': {特征: binner}, 'clf': LogisticClassifier,
         'scorecard': Scorecard, 'master_scale': DataFrame(可选),
         'features': list[str]}

    返回
    ----
    {pd, score, grade(可选), reason_codes: list[str], woe: dict}
    缺失键按 NaN 处理（走 missing bin / 中性 WOE，生产兜底）。
    """
    feats = artifacts['features']
    missing = [c for c in feats if c not in raw]
    if missing:
        # 不报错：缺失走 missing bin（与训练时一致），但要留痕
        pass

    row = pd.DataFrame([{c: raw.get(c, np.nan) for c in feats}])

    X = pd.DataFrame(index=row.index)
    woe_values = {}
    for c in feats:
        b = artifacts['binners'][c]
        X[c] = b.transform(row, c)
        woe_values[c] = float(X[c].iloc[0])

    clf = artifacts['clf']
    scorer = artifacts['scorecard']
    p = float(clf.predict_proba(X)[0])
    score = float(scorer.score(X)[0])

    result = {
        'pd': round(p, 4),
        'score': round(score, 1),
        'woe': {k: round(v, 4) for k, v in woe_values.items()},
    }

    if 'master_scale' in artifacts and artifacts['master_scale'] is not None:
        grade = int(assign_grades(np.array([score]),
                                  artifacts['master_scale'])[0])
        result['grade'] = grade

    rc = generate_reason_codes(scorer, X, top_k=3)
    result['reason_codes'] = [str(rc.iloc[0][f'reason_{k}'])
                              for k in range(1, 4)]
    result['missing_fields'] = missing
    return result


def decision(score: float, reject_cut: float = 530.0,
             accept_cut: float = 570.0) -> str:
    """三档审批动作（与 M10 classify_scores 同阈值语义）。"""
    if score < reject_cut:
        return 'Reject'
    if score < accept_cut:
        return 'Review'
    return 'Accept'
