import numpy as np
import pandas as pd
import pytest

from src.modeling import LogisticClassifier
from src.reason_codes import (FEATURE_LABELS, format_rejection_notice,
                              generate_reason_codes)
from src.scorecard import Scorecard


def _fit_scorer(n=3000, seed=42):
    """数值 WOE 型评分卡（真实管线中 X 是 WOE 编码后的数值矩阵）：
    低 fico / 高 dti / 大额贷款 = 高风险。"""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        'fico_n': rng.uniform(600, 850, n),
        'dti_n': rng.uniform(0, 40, n),
        'revenue': rng.uniform(2e4, 3e5, n),
        'loan_amnt': rng.uniform(1e3, 4e4, n),
    })
    z = (0.01 * (620 - X['fico_n']) + 0.03 * X['dti_n']
         + 0.00004 * X['loan_amnt'] - 0.00001 * X['revenue'])
    p = 1 / (1 + np.exp(-z))
    y = (rng.uniform(0, 1, n) < p).astype(int)
    clf = LogisticClassifier().fit(X, y)
    scorer = Scorecard().fit(clf.beta(), list(X.columns))
    return scorer, X


def test_reason_codes_structure():
    scorer, X = _fit_scorer()
    rc = generate_reason_codes(scorer, X.head(50), top_k=3)
    assert list(rc.columns) == ['total_score', 'reason_1', 'reason_2', 'reason_3']
    assert len(rc) == 50


def test_reason_codes_are_most_negative_contributors():
    scorer, X = _fit_scorer()
    sub = X.head(100)
    rc = generate_reason_codes(scorer, sub, top_k=2)
    comp = scorer.score_components(sub)
    feats = [c for c in comp.columns if c not in ('intercept', 'total')]
    for idx in sub.index[:20]:
        worst2 = comp.loc[idx, feats].nsmallest(2).index.tolist()
        assert FEATURE_LABELS[worst2[0]] in rc.loc[idx, 'reason_1']
        assert FEATURE_LABELS[worst2[1]] in rc.loc[idx, 'reason_2']


def test_reason_codes_uses_business_labels():
    scorer, X = _fit_scorer()
    rc = generate_reason_codes(scorer, X.head(10), top_k=1)
    assert 'WOE' not in rc['reason_1'].iloc[0]          # 给人读，不是给模型读
    assert any(v in rc['reason_1'].iloc[0] for v in FEATURE_LABELS.values())


def test_rejection_notice_contains_required_elements():
    scorer, X = _fit_scorer()
    rc = generate_reason_codes(scorer, X, top_k=3)
    # 挑一个低分申请人（模拟被拒）
    worst = rc.loc[[rc['total_score'].idxmin()]].iloc[0]
    notice = format_rejection_notice(worst, applicant_id='APP-001', cutoff=rc['total_score'].median())
    assert 'Adverse Action Notice' in notice
    assert 'APP-001' in notice
    assert '1.' in notice and '2.' in notice           # 逐条列理由
    assert 'credit report' in notice                    # FCRA 权利告知


def test_approved_applicant_gets_no_notice():
    scorer, X = _fit_scorer()
    rc = generate_reason_codes(scorer, X, top_k=3)
    best = rc.loc[[rc['total_score'].idxmax()]].iloc[0]
    out = format_rejection_notice(best, cutoff=rc['total_score'].min() - 10)
    assert 'no adverse action notice' in out


def test_reason_codes_raise_on_bad_top_k():
    scorer, X = _fit_scorer()
    with pytest.raises(ValueError):
        generate_reason_codes(scorer, X.head(5), top_k=0)
