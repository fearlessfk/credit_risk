"""M5 生产代码：Logistic 回归（sklearn 精确 MLE 求解）。

教学版（notebook M5.2/M5.3）用手写梯度下降理解原理；生产版用
sklearn.linear_model.LogisticRegression 求解同一个目标——伯努利 MLE：
- 求解器（L-BFGS）比手工定步长梯度下降更稳定、可收敛、可复现
- 默认 penalty=None（无正则），与手写版 / statsmodels.Logit 的 NLL 目标一致
- 统一暴露 fit / predict / log_odds / beta，供评分卡直接消费
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def sigmoid(z) -> np.ndarray:
    """sigmoid(z) = 1 / (1 + e^(-z))，输出被锁在 (0, 1)。"""
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def nll(y_true, p_pred) -> float:
    """伯努利负对数似然（交叉熵），供测试/验证复用。"""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_pred, dtype=float)
    eps = 1e-9
    return float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))


class LogisticClassifier:
    """生产版逻辑回归封装：统一 fit / predict / log_odds / beta 接口。

    用法
    ----
        clf = LogisticClassifier().fit(X_woe, y)
        clf.beta()                     # [intercept, beta1, beta2, ...] 给评分卡
        clf.log_odds(X_woe)            # z = β0 + Σβx
        clf.predict_proba(X_woe)       # 违约概率
    """

    def __init__(self, C: float = 1.0, max_iter: int = 1000,
                 random_state: int | None = 42):
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        # penalty=None：无正则 MLE。信用评分卡通常不引入 L2 收缩，
        # 以免系数被拉向 0 后无法通过业务解释（β 符号/大小需可解释）。
        self.model_ = LogisticRegression(
            penalty=None,
            C=C,
            solver='lbfgs',
            max_iter=max_iter,
            random_state=random_state,
        )
        self.feature_names_: list[str] = []

    def _validate_X(self, X: pd.DataFrame | np.ndarray, name: str = 'X') -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f'{name} 必须是二维数组，收到 {arr.ndim} 维')
        if np.isnan(arr).any():
            raise ValueError(f'{name} 含 NaN：请在特征层把缺失编为 WOE bin，不要传入模型')
        if np.isinf(arr).any():
            raise ValueError(f'{name} 含 inf：特征数值溢出，请检查分箱/WOE 计算')
        return arr

    def _validate_y(self, y) -> np.ndarray:
        arr = np.asarray(y)
        if arr.ndim != 1:
            raise ValueError(f'y 必须是一维数组，收到 {arr.ndim} 维')
        if not set(np.unique(arr)).issubset({0, 1}):
            raise ValueError('y 只能是 0/1（违约=1），请检查目标变量编码')
        return arr.astype(int)

    def fit(self, X, y, sample_weight=None) -> 'LogisticClassifier':
        X_arr = self._validate_X(X)
        y_arr = self._validate_y(y)
        if len(X_arr) != len(y_arr):
            raise ValueError(f'X 行数 {len(X_arr)} 与 y 长度 {len(y_arr)} 不一致')

        if sample_weight is not None:
            w = np.asarray(sample_weight, dtype=float)
            if w.ndim != 1 or len(w) != len(y_arr):
                raise ValueError(f'sample_weight 必须是一维且长度 = y，收到 {w.shape}')
            if (w < 0).any():
                raise ValueError('sample_weight 不能为负')

        self.model_.fit(X_arr, y_arr, sample_weight=sample_weight)
        if hasattr(X, 'columns'):
            self.feature_names_ = list(X.columns)
        else:
            self.feature_names_ = [f'x{j}' for j in range(X_arr.shape[1])]
        return self

    def log_odds(self, X) -> np.ndarray:
        """线性组合 z = β0 + β1x1 + ...（评分卡直接消费它）。"""
        if not self._is_fitted():
            raise RuntimeError('请先调用 fit() 训练模型')
        X_arr = self._validate_X(X)
        return self.model_.intercept_[0] + X_arr @ self.model_.coef_[0]

    def predict_proba(self, X) -> np.ndarray:
        """违约概率 P(Y=1|X) = sigmoid(z)。"""
        if not self._is_fitted():
            raise RuntimeError('请先调用 fit() 训练模型')
        X_arr = self._validate_X(X)
        return self.model_.predict_proba(X_arr)[:, 1]

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        """按阈值输出 0/1 预测（默认 0.5）。"""
        return (self.predict_proba(X) >= threshold).astype(int)

    def beta(self) -> np.ndarray:
        """[intercept, β1, β2, ...]，顺序与 feature_names_ 对齐，评分卡直接消费。"""
        if not self._is_fitted():
            raise RuntimeError('请先调用 fit() 训练模型')
        return np.r_[self.model_.intercept_[0], self.model_.coef_[0]]

    def _is_fitted(self) -> bool:
        return hasattr(self.model_, 'coef_')


def recalibrate_intercept(clf: LogisticClassifier, X_cal, y_cal,
                          tol: float = 1e-6, max_iter: int = 50) -> dict:
    """M8 校准闭环：在校准集上平移截距，修复 PD 的系统性偏差（recalibration）。

    背景：H-L 检验发现 OOT 校准不合格（预测均值 17.6% vs 实际 22.95%），
    属 population drift 导致的整体偏移，而非排序失效——修复用截距平移
    （单参数 Platt scaling），不动斜率，排序（KS/AUC）严格不变。

    数据红线：X_cal/y_cal 必须来自 train 内部按时间切出的尾部切片
    （dev/cal split），**绝不允许用 OOT 校准**——否则 OOT 验证被污染。

    数学：δ = ln(actual_rate / predicted_rate) 作用于 logit 空间。
    因 sigmoid 非线性，单步平移只能近似对齐；这里做不动点迭代
    δ_{k+1} = δ_k + ln(actual/mean_p(δ_k))，直到均值概率精确收敛
    （|mean_p - actual| < tol，通常 <10 次迭代）。

    就地修改 clf 并返回诊断信息 dict（gap_logit / pred_before /
    pred_after / actual_rate / n_iter）。
    """
    if not clf._is_fitted():
        raise RuntimeError('请先 fit 再 recalibrate')

    y = np.asarray(y_cal, dtype=float)
    actual_rate = float(y.mean())
    pred_before = float(clf.predict_proba(X_cal).mean())
    if pred_before <= 0 or pred_before >= 1:
        raise ValueError(f'校准集预测均值非法: {pred_before}')
    if actual_rate <= 0 or actual_rate >= 1:
        raise ValueError(f'校准集实际违约率必须为 (0,1)，收到 {actual_rate}')

    beta0_orig = float(clf.model_.intercept_[0])
    delta = 0.0
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        clf.model_.intercept_[0] = beta0_orig + delta
        mean_p = float(clf.predict_proba(X_cal).mean())
        if abs(mean_p - actual_rate) < tol:
            break
        delta += float(np.log(actual_rate / mean_p))

    clf.model_.intercept_[0] = beta0_orig + delta

    return {
        'gap_logit': round(delta, 4),
        'pred_before': round(pred_before, 4),
        'pred_after': round(float(clf.predict_proba(X_cal).mean()), 4),
        'actual_rate': round(actual_rate, 4),
        'n_iter': n_iter,
    }