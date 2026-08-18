"""M12.5 生产代码：业务翻译（管理层摘要 / 止损线）。

业务：把 M5-M12 的技术输出翻成管理层语言——风险画像、止损线检查、行动建议。
这是从"会建模"到"懂业务"的翻译层，产出是一页纸 markdown 摘要。

用法
----
    summary = business_summary(portfolio, res, conc, notes)
    status, msg = risk_appetite_check(ecl_ratio, appetite_limit)
"""

from __future__ import annotations

import numpy as np


def risk_appetite_check(ecl_ratio: float, appetite_limit: float) -> tuple[str, str]:
    """止损线检查：ECL 占组合比 vs 管理层可承受上限。

    返回 (status, message)：status ∈ {'OK', '超限'}。
    超限 = ECL 占比超过风险偏好 → 触发收紧动作。
    """
    if ecl_ratio < 0 or appetite_limit < 0:
        raise ValueError('ecl_ratio 与 appetite_limit 必须非负')
    if ecl_ratio <= appetite_limit:
        return 'OK', '风险在偏好内'
    return '超限', '需收紧审批或提高定价'


def risk_level(ecl_ratio: float) -> str:
    """风险定性：按 ECL 占比给一句话评级（供摘要使用）。"""
    if ecl_ratio < 0.05:
        return '低'
    if ecl_ratio < 0.10:
        return '中等'
    if ecl_ratio < 0.20:
        return '中等偏高'
    return '高'


def business_summary(portfolio: dict, ecl_res: dict, conc: dict,
                     attribution_notes: list[str]) -> str:
    """管理层一页纸摘要（markdown 文本）。

    参数
    ----
    portfolio : {'exp', 'n', 'pd'} 组合贷款总额/客户数/预测违约率
    ecl_res   : portfolio_ecl 的返回（ecl_total/ecl_ratio/...）
    conc      : concentration_share 的返回（top_groups/top_share/n_groups）
    attribution_notes : 归因翻译成的行动建议列表
    """
    exp = float(portfolio.get('exp', 0))
    n = int(portfolio.get('n', 0))
    pd_ = float(portfolio.get('pd', 0))
    ecl_total = float(ecl_res.get('ecl_total', 0))
    ecl_ratio = float(ecl_res.get('ecl_ratio', 0))
    top_share = float(conc.get('top_share', 0))
    n_groups = int(conc.get('n_groups', 0))

    lines = ['# 管理层风险摘要', '']
    lines.append('## 一、组合概况')
    lines.append(f'- 组合贷款: ${exp / 1e9:.2f}B')
    lines.append(f'- 客户数: {n:,}')
    lines.append(f'- 预测违约率: {pd_ * 100:.1f}%')
    lines.append(f'- 风险定性: {risk_level(ecl_ratio)}')
    lines.append('')
    lines.append('## 二、预期信用损失')
    lines.append(f'- 组合 ECL: ${ecl_total / 1e8:.1f} 亿')
    lines.append(f'- ECL 占组合: {ecl_ratio * 100:.2f}%')
    lines.append('')
    lines.append('## 三、风险集中度')
    lines.append(f'- 前 {len(conc.get("top_groups", []))} 类用途贡献 '
                 f'{top_share:.1f}% ECL（共 {n_groups} 类）')
    lines.append('')
    lines.append('## 四、行动建议')
    if attribution_notes:
        for note in attribution_notes:
            lines.append(f'- {note}')
    else:
        lines.append('- 无（请补充归因结论）')
    return '\n'.join(lines)


def build_management_summary_report(portfolio: dict, ecl_res: dict, conc: dict,
                                    attribution_notes: list[str],
                                    path: str) -> str:
    """生成管理层摘要并写入文件（markdown）。返回写入路径。"""
    content = business_summary(portfolio, ecl_res, conc, attribution_notes)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content + '\n')
    return path