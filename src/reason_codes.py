"""Reason Codes（拒贷理由码）：合规功能，不是可视化。

业务与合规
----------
美国 FCRA / Reg B（以及欧洲等价的数据保护/征信条例）要求：拒绝信贷申请
必须给出具体理由（adverse action reason codes），且理由必须来自
**对该申请人总分扣分最多的 top 2-4 个特征**（ScoreCardModel 监管最佳实践原文）。

实现基础：评分卡是线性可加的——`Scorecard.score_components()` 已把总分拆成
每特征的分项贡献。本模块把它翻译成监管语言：
    reason = 扣分最多（分项贡献最负）的特征 + 该特征的当前取值区间。

用法
----
    rc = generate_reason_codes(scorer, X_oot, top_k=3)
    notice = format_rejection_notice(rc.iloc[0])
"""

from __future__ import annotations

import pandas as pd

from src.scorecard import Scorecard

# 特征的业务化名称（拒贷通知书给人读，不给人读 WOE 列名）
FEATURE_LABELS = {
    'fico_n': 'Credit score (FICO)',
    'dti_n': 'Debt-to-income ratio',
    'revenue': 'Annual income',
    'loan_amnt': 'Loan amount requested',
    'purpose': 'Loan purpose',
    'home_ownership_n': 'Home ownership status',
    'emp_length': 'Employment length',
}

# 扣分方向的业务话术（WOE 空间的通用解释：负贡献 = 比"平均安全水平"更危险）
_GENERIC_REASON = '{label} below/e worse than the population average level'


def generate_reason_codes(scorer: Scorecard, X: pd.DataFrame,
                          top_k: int = 3,
                          feature_labels: dict | None = None) -> pd.DataFrame:
    """给每个申请人生成 top_k 个拒贷理由（扣分最多的特征）。

    返回 DataFrame（行与 X 对齐）：
    - total_score：总分
    - reason_1..reason_k：扣分最多的 k 个特征（业务名 + 分项扣分值）
    仅供分数低于 cutoff 的申请人使用（合规上 reason codes 只对被拒者披露）。
    """
    if top_k < 1:
        raise ValueError(f'top_k 必须 >= 1，收到 {top_k}')
    labels = feature_labels or FEATURE_LABELS

    comp = scorer.score_components(X)          # 各特征分项 + intercept + total
    feat_cols = [c for c in comp.columns if c not in ('intercept', 'total')]
    sm = comp[feat_cols]                        # 分项贡献矩阵

    out = pd.DataFrame(index=X.index)
    out['total_score'] = comp['total']

    # 每行取扣分最重（最负）的 top_k 个特征
    order = sm.apply(lambda row: row.nsmallest(top_k).index.tolist(), axis=1)
    for k in range(1, top_k + 1):
        out[f'reason_{k}'] = [
            f'{labels.get(c, c)} ({sm.loc[idx, c]:+.0f} pts)'
            if c is not None else None
            for idx, c in order.map(
                lambda lst: lst[k - 1] if len(lst) >= k else None).items()
        ]
    return out


def format_rejection_notice(row: pd.Series, applicant_id=None,
                            cutoff: float = 530.0) -> str:
    """把一行 reason codes 渲染成模拟拒贷通知书（markdown）。

    参数
    ----
    row : generate_reason_codes 输出的一行
    applicant_id : 申请人标识（脱敏 ID）
    cutoff : 拒贷分数线（低于此值才出具本通知）
    """
    score = float(row['total_score'])
    if score >= cutoff:
        return (f'Applicant {applicant_id}: score {score:.0f} >= cutoff {cutoff:.0f} — '
                'approved band, no adverse action notice required.')

    reasons = [str(v) for v in row.filter(like='reason_').tolist() if str(v) != 'None']
    lines = [
        '# Adverse Action Notice (Simulated)',
        '',
        f'Dear Applicant {applicant_id if applicant_id is not None else "[ID]"},',
        '',
        'We are unable to approve your application at this time.',
        f'Your credit score: **{score:.0f}** (approval threshold: {cutoff:.0f}).',
        '',
        'The principal factors that adversely affected your score were:',
    ]
    for i, r in enumerate(reasons, start=1):
        lines.append(f'{i}. {r}')
    lines += [
        '',
        ('Note: factor weights are derived from a WOE scorecard; "below/worse than '
         'average" is relative to the development population.'),
        '',
        'You have the right to request a free copy of your credit report.',
    ]
    return '\n'.join(lines)
