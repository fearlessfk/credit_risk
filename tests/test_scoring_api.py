import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import CategoryWOEBinner, WOEBinner
from src.master_scale import build_master_scale
from src.modeling import LogisticClassifier
from src.scoring_api import decision, score_one_application
from src.scorecard import Scorecard


def _artifacts(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        'fico_n': rng.uniform(600, 850, n),
        'dti_n': rng.uniform(0, 40, n),
        'purpose': rng.choice(['debt_consolidation', 'credit_card'], n),
    })
    z = 0.012 * (620 - df['fico_n']) + 0.03 * df['dti_n']
    p = 1 / (1 + np.exp(-z))
    df['Default'] = (rng.uniform(0, 1, n) < p).astype(int)

    binners = {
        'fico_n': WOEBinner(q=5).fit(df, 'fico_n'),
        'dti_n': WOEBinner(q=5).fit(df, 'dti_n'),
        'purpose': CategoryWOEBinner(min_samples=100).fit(df, 'purpose'),
    }
    X = pd.DataFrame({c: binners[c].transform(df, c) for c in binners})
    clf = LogisticClassifier().fit(X, df['Default'])
    scorer = Scorecard().fit(clf.beta(), list(X.columns))
    scores = scorer.score(X)
    ms = build_master_scale(scores, clf.predict_proba(X),
                            df['Default'].to_numpy(), n_grades=8)
    return {'binners': binners, 'clf': clf, 'scorecard': scorer,
            'master_scale': ms, 'features': list(X.columns)}


def test_score_one_application_full_chain():
    art = _artifacts()
    res = score_one_application(
        {'fico_n': 620, 'dti_n': 30, 'purpose': 'credit_card'}, art)
    assert 0 < res['pd'] < 1
    assert 300 < res['score'] < 900
    assert 1 <= res['grade'] <= 8
    assert len(res['reason_codes']) == 3
    assert res['missing_fields'] == []


def test_score_one_application_missing_field_walks_missing_bin():
    art = _artifacts()
    res = score_one_application({'fico_n': 700}, art)   # dti 和 purpose 都缺
    assert res['missing_fields'] == ['dti_n', 'purpose']
    assert np.isfinite(res['score'])                     # 不崩，走 missing/中性 WOE


def test_score_riskier_application_gets_lower_score():
    art = _artifacts()
    good = score_one_application({'fico_n': 800, 'dti_n': 5,
                                  'purpose': 'credit_card'}, art)
    bad = score_one_application({'fico_n': 610, 'dti_n': 38,
                                 'purpose': 'credit_card'}, art)
    assert bad['score'] < good['score']
    assert bad['pd'] > good['pd']
    assert bad['grade'] >= good['grade']


def test_unseen_category_walks_other_bin():
    art = _artifacts()
    res = score_one_application({'fico_n': 700, 'dti_n': 10,
                                 'purpose': 'brand_new_purpose'}, art)
    assert np.isfinite(res['score'])                     # OTHER 兜底，不崩


def test_decision_three_tiers():
    assert decision(500) == 'Reject'
    assert decision(550) == 'Review'
    assert decision(600) == 'Accept'
