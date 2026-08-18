import numpy as np
import pytest

from src.reporting import (build_management_summary_report, business_summary,
                           risk_appetite_check, risk_level)


def test_risk_appetite_check_ok():
    status, msg = risk_appetite_check(0.08, 0.10)
    assert status == 'OK'
    assert '偏好' in msg


def test_risk_appetite_check_exceeded():
    status, msg = risk_appetite_check(0.085, 0.08)
    assert status == '超限'
    assert '收紧' in msg


def test_risk_appetite_check_exact_boundary_ok():
    status, _ = risk_appetite_check(0.08, 0.08)
    assert status == 'OK'          # 恰等于上限视为容忍内


def test_risk_appetite_check_negative_raises():
    with pytest.raises(ValueError):
        risk_appetite_check(-0.1, 0.1)


def test_risk_level_tiers():
    assert risk_level(0.03) == '低'
    assert risk_level(0.07) == '中等'
    assert risk_level(0.12) == '中等偏高'
    assert risk_level(0.25) == '高'


def test_business_summary_contains_sections():
    summary = business_summary(
        portfolio={'exp': 5.79e9, 'n': 404305, 'pd': 0.176},
        ecl_res={'ecl_total': 4.9e8, 'ecl_ratio': 0.085},
        conc={'top_groups': ['a', 'b', 'c', 'd', 'e'], 'top_share': 95.4, 'n_groups': 13},
        attribution_notes=['note1', 'note2'],
    )
    for section in ['# 管理层风险摘要', '## 一、组合概况', '## 二、预期信用损失',
                    '## 三、风险集中度', '## 四、行动建议']:
        assert section in summary
    assert '$5.79B' in summary
    assert '95.4%' in summary
    assert 'note1' in summary and 'note2' in summary


def test_business_summary_no_notes():
    summary = business_summary(
        portfolio={'exp': 1e9, 'n': 10, 'pd': 0.1},
        ecl_res={'ecl_total': 1e7, 'ecl_ratio': 0.01},
        conc={'top_groups': ['a'], 'top_share': 50, 'n_groups': 2},
        attribution_notes=[],
    )
    assert '无' in summary


def test_build_management_summary_report_writes_file(tmp_path):
    p = tmp_path / 'summary.md'
    out = build_management_summary_report(
        portfolio={'exp': 1e9, 'n': 100, 'pd': 0.1},
        ecl_res={'ecl_total': 1e7, 'ecl_ratio': 0.01},
        conc={'top_groups': ['a'], 'top_share': 50, 'n_groups': 2},
        attribution_notes=['note'],
        path=str(p),
    )
    assert out == str(p)
    assert p.exists()
    assert '管理层' in p.read_text(encoding='utf-8')