"""M15 生产代码：模型监控（Model Monitoring）。

业务：模型上线后定期喂新数据，看 PSI（分布漂移）、校准（概率偏差）、
区分度（KS/AUC）是否仍在可接受范围。超阈值自动预警。

监控是流程：每个周期重算指标，超阈值触发 recalibration 或重训。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.validation import hl_test, ks, psi


def psi_alert(psi_value: float) -> str:
    """PSI 预警：<0.1 稳定 / 0.1~0.25 关注 / >0.25 漂移重训。"""
    if psi_value < 0.1:
        return '稳定'
    if psi_value < 0.25:
        return '关注'
    return '漂移，需重训'


def calibration_deviation(pred_prob, y_actual, threshold: float = 0.03) -> tuple[float, str]:
    """校准监控：预测违约率 vs 实际违约率的偏差。

    返回 (偏差, 预警信息)。偏差 > threshold 建议 recalibration。
    """
    p = float(np.asarray(pred_prob).mean())
    a = float(np.asarray(y_actual).mean())
    dev = a - p
    if abs(dev) > threshold:
        return round(dev, 4), f'校准漂移 {dev:+.4f}，建议 recalibration'
    return round(dev, 4), '校准可接受'


def discrimination_alert(auc_value: float, floor: float = 0.60) -> str:
    """区分度预警：OOT AUC 低于下限触发。"""
    if auc_value < floor:
        return f'AUC {auc_value:.4f} < 底线 {floor}，区分度退化'
    return f'AUC {auc_value:.4f} 正常'


def monitor_report(scores_base, scores_monitor, pred_prob, y_actual,
                   auc: float | None = None) -> pd.DataFrame:
    """监控报告：PSI / 校准偏差 / 区分度 汇总表。"""
    psi_val = psi(scores_base, scores_monitor)
    cal_dev, cal_msg = calibration_deviation(pred_prob, y_actual)

    rows = {
        '指标': ['PSI', '校准偏差', '区分度(AUC)'],
        '数值': [
            round(psi_val, 4),
            cal_dev,
            round(auc, 4) if auc is not None else None,
        ],
        '预警': [
            psi_alert(psi_val),
            cal_msg,
            discrimination_alert(auc) if auc is not None else '未提供',
        ],
    }
    return pd.DataFrame(rows)