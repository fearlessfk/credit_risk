"""评分卡可视化（P1）：WOE 图 / master scale 图 / rolling backtest 图。

matplotlib Agg 后端（无显示环境也能出图存文件）。图是给人看的，
数值真相以 table_ / 报告为准。
"""

from __future__ import annotations

import matplotlib
matplotlib.use('Agg')          # 无头环境安全
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.feature_engineering import WOEBinner


def _bin_labels(binner: WOEBinner) -> list[str]:
    """箱区间的短标签：(-inf, 660] / (660, 710] / (710, inf] -> '<=660' 等。"""
    labels = []
    for iv in binner.table_.index:
        lo, hi = iv.left, iv.right
        def fmt(v):
            return '-inf' if np.isneginf(v) else ('inf' if np.isposinf(v) else f'{v:g}')
        labels.append(f'({fmt(lo)},{fmt(hi)}]')
    return labels


def plot_woe(binner: WOEBinner, feature_label: str = '',
             ax=None) -> plt.Axes:
    """单特征 WOE 柱状 + 违约率折线（双轴）+ 每箱样本量标注。

    行业标准诊断图（等价 scorecardpy::woebin_plot）：
    - 柱 = WOE（正=安全箱，负=危险箱）
    - 折线 = 该箱实际违约率
    - 柱下数字 = 样本量（小样本箱的 WOE 不可信，一眼识别）
    """
    if binner.table_ is None:
        raise RuntimeError('请先 fit 再画图')

    t = binner.table_
    labels = _bin_labels(binner)
    x = np.arange(len(t))

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))

    colors = ['#2e7d32' if w >= 0 else '#c62828' for w in t['woe']]
    ax.bar(x, t['woe'], color=colors, alpha=0.75, label='WOE')
    ax.axhline(0, color='gray', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('WOE')
    title = feature_label or 'Feature'
    mono = 'monotonic' if binner.is_monotonic_ else 'NON-monotonic'
    ax.set_title(f'{title}: WOE ({mono}), IV={binner.iv_:.4f}')

    ax2 = ax.twinx()
    ax2.plot(x, t['default_rate'], 'o-', color='#1565c0', lw=1.5, label='default rate')
    ax2.set_ylabel('default rate', color='#1565c0')
    ax2.tick_params(axis='y', labelcolor='#1565c0')

    for xi, n in zip(x, t['count']):
        ax.annotate(f'n={int(n):,}', (xi, 0), ha='center', va='bottom' if t['woe'].iloc[0] >= 0 else 'top',
                    fontsize=7, color='dimgray',
                    xytext=(0, -14), textcoords='offset points')
    ax.figure.tight_layout()
    return ax


def plot_master_scale(ms: pd.DataFrame, ax=None) -> plt.Axes:
    """master scale：每级模型 PD vs 实际违约率 双序列 + calib_ratio 副轴。"""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))

    x = ms.index.to_numpy()
    w = 0.38
    ax.bar(x - w / 2, ms['mean_pd'], width=w, label='model PD', color='#5e35b1', alpha=0.8)
    if 'bad_rate' in ms.columns:
        ax.bar(x + w / 2, ms['bad_rate'], width=w, label='actual bad rate', color='#ef6c00', alpha=0.8)
        ax2 = ax.twinx()
        ax2.plot(x, ms['calib_ratio'], 'k^--', lw=1, ms=4, label='calib ratio')
        ax2.axhline(1.0, color='gray', ls=':', lw=0.8)
        ax2.set_ylabel('calib ratio (actual/model)')
    ax.set_xlabel('grade (1=best)')
    ax.set_ylabel('PD / bad rate')
    ax.set_title('Master Scale: model PD vs actual (12 grades)')
    ax.legend(loc='upper left', fontsize=8)
    ax.figure.tight_layout()
    return ax


def plot_rolling_backtest(bt: pd.DataFrame, ax=None) -> plt.Axes:
    """rolling backtest 回放：KS/AUC 左轴 + 校准缺口右轴，横轴=验证年份。"""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))

    x = bt['test_year'].to_numpy()
    ax.plot(x, bt['auc'], 'o-', label='AUC', color='#1565c0')
    ax.plot(x, bt['ks'], 's-', label='KS', color='#2e7d32')
    ax.set_xlabel('test year (rolling origin)')
    ax.set_ylabel('AUC / KS')
    ax.set_ylim(0, 1)

    if 'gap' in bt.columns:
        ax2 = ax.twinx()
        ax2.bar(x, bt['gap'], alpha=0.25, color='#c62828', label='calib gap')
        ax2.axhline(0, color='gray', lw=0.8)
        ax2.set_ylabel('actual - predicted PD', color='#c62828')

    ax.set_title('Rolling-origin backtest: discrimination & calibration over time')
    ax.legend(loc='upper left', fontsize=8)
    ax.figure.tight_layout()
    return ax


def save_fig(ax, path) -> str:
    """保存并关闭（返回路径，供报告引用）。"""
    ax.figure.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(ax.figure)
    return str(path)
