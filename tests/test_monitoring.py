import numpy as np
import pytest

from src.monitoring import (calibration_deviation, discrimination_alert,
                            monitor_report, psi_alert)


def test_psi_alert_tiers():
    assert psi_alert(0.02) == '稳定'
    assert psi_alert(0.15) == '关注'
    assert psi_alert(0.30) == '漂移，需重训'


def test_calibration_deviation_ok():
    p = np.full(1000, 0.10)
    y = np.full(1000, 0.11)          # 偏差 +0.01，阈值 0.03 内
    dev, msg = calibration_deviation(p, y, threshold=0.03)
    assert '可接受' in msg


def test_calibration_deviation_warns():
    p = np.full(1000, 0.10)
    y = np.full(1000, 0.17)          # 偏差 +0.07
    dev, msg = calibration_deviation(p, y, threshold=0.03)
    assert 'recalibration' in msg
    assert dev == pytest.approx(0.07)


def test_discrimination_alert():
    assert '退化' in discrimination_alert(0.55, floor=0.60)
    assert '正常' in discrimination_alert(0.70, floor=0.60)


def test_monitor_report_structure():
    scores_base = np.random.default_rng(1).normal(600, 50, 3000)
    scores_monitor = scores_base + 0.05
    pred = np.full(3000, 0.10)
    y = np.full(3000, 0.12)
    report = monitor_report(scores_base, scores_monitor, pred, y, auc=0.70)
    assert list(report.columns) == ['指标', '数值', '预警']
    assert len(report) == 3
    assert 'PSI' in report['指标'].values