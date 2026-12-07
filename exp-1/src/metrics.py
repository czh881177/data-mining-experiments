"""评价指标：RMSE、NRMSE、相关系数、以及"仅缺失位置"的评价变体。

对应实验要求中的"相关系数和 RMSE/NRMSE 对比"。

定义
----
RMSE   = sqrt(mean((x_hat - x)^2))                      全序列
NRMSE  = RMSE / (max(x) - min(x))                       原文常用归一化方式
corr   = Pearson 相关系数（按维度计算后取平均）
M-RMSE = 只在真实缺失位置计算的 RMSE（更能反映恢复能力）
"""
from __future__ import annotations

import numpy as np


def rmse(true: np.ndarray, pred: np.ndarray,
         mask: np.ndarray | None = None) -> float:
    if mask is None:
        diff = pred - true
    else:
        diff = (pred - true)[mask]
    return float(np.sqrt(np.mean(diff ** 2)))


def nrmse(true: np.ndarray, pred: np.ndarray,
          mask: np.ndarray | None = None) -> float:
    """用真值的峰峰值归一化。"""
    rng = float(np.max(true) - np.min(true))
    return rmse(true, pred, mask) / (rng + 1e-12)


def corrcoef_mean(true: np.ndarray, pred: np.ndarray) -> float:
    """按维度计算 Pearson 相关系数后取平均。"""
    out = []
    for j in range(true.shape[1]):
        a, b = true[:, j], pred[:, j]
        sa, sb = np.std(a), np.std(b)
        if sa < 1e-12 or sb < 1e-12:
            continue
        out.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(out)) if out else float("nan")


def evaluate(true: np.ndarray, pred: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    """完整指标集合。obs 为观测掩码，~obs 即真实缺失位置。"""
    missing = ~obs.astype(bool)
    res = {
        "RMSE": rmse(true, pred),
        "NRMSE": nrmse(true, pred),
        "Corr": corrcoef_mean(true, pred),
    }
    if missing.sum() > 0:
        res["M_RMSE"] = rmse(true, pred, missing)
        res["M_NRMSE"] = nrmse(true, pred, missing)
        res["M_Corr"] = _corr_missing(true, pred, missing)
    else:
        res["M_RMSE"] = float("nan")
        res["M_NRMSE"] = float("nan")
        res["M_Corr"] = float("nan")
    return res


def _corr_missing(true: np.ndarray, pred: np.ndarray,
                  missing: np.ndarray) -> float:
    """只在缺失位置上（沿时间拼接）计算相关系数。"""
    vals_t, vals_p = [], []
    for j in range(true.shape[1]):
        sel = missing[:, j]
        if sel.sum() < 3:
            continue
        a, b = true[sel, j], pred[sel, j]
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            continue
        vals_t.append(np.corrcoef(a, b)[0, 1])
    return float(np.mean(vals_t)) if vals_t else float("nan")
