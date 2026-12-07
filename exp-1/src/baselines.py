"""基线填充方法（不需要训练，或仅做经典矩阵补全）。

实现的方法：
  * zero        : 零填充
  * mean        : 维度均值填充
  * linear      : 沿时间维线性插值（两端用最近邻外推）
  * knn         : 时间维近邻加权填充（用相邻时刻的观测做加权平均）
  * itersvd     : 迭代软阈值 SVD 矩阵补全（SoftImpute，类比 EM/PCA 类经典方法）
  * ridge_delay : 延迟嵌入岭回归（动力学信息的经典最小二乘版本，作为原文方法的线性对照）

统一接口：fit_predict(x_obs (T,D) 含 nan, ...) -> (T,D) 完整估计
"""
from __future__ import annotations

import numpy as np

from .utils import Timer


# ----------------------------------------------------------------------------
# 简单统计填充
# ----------------------------------------------------------------------------


def fill_zero(x: np.ndarray) -> np.ndarray:
    out = np.array(x, dtype=np.float64, copy=True)
    out[np.isnan(out)] = 0.0
    return out


def fill_mean(x: np.ndarray) -> np.ndarray:
    out = np.array(x, dtype=np.float64, copy=True)
    nan_mask = np.isnan(out)
    col_mean = np.nanmean(np.where(nan_mask, np.nan, out), axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    idx = np.where(nan_mask)
    out[idx] = np.take(col_mean, idx[1])
    return out


def fill_linear(x: np.ndarray) -> np.ndarray:
    """沿时间维线性插值；全缺维度退化为 0，端点为最近邻外推。"""
    out = np.array(x, dtype=np.float64, copy=True)
    t, d = out.shape
    tt = np.arange(t, dtype=np.float64)
    for j in range(d):
        col = out[:, j]
        ok = ~np.isnan(col)
        if ok.sum() == 0:
            out[:, j] = 0.0
            continue
        if ok.sum() == 1:
            out[:, j] = col[ok][0]
            continue
        out[:, j] = np.interp(tt, tt[ok], col[ok])
    return out


def fill_knn(x: np.ndarray, k: int = 6) -> np.ndarray:
    """时间维 k 近邻加权填充：缺失点由其前后最近 k 个观测值距离加权平均。"""
    out = np.array(x, dtype=np.float64, copy=True)
    t, d = out.shape
    for j in range(d):
        col = out[:, j]
        obs_idx = np.flatnonzero(~np.isnan(col))
        if obs_idx.size == 0:
            out[:, j] = 0.0
            continue
        for i in np.flatnonzero(np.isnan(col)):
            dist = np.abs(obs_idx - i).astype(np.float64)
            order = np.argsort(dist)[:k]
            w = 1.0 / (dist[order] + 1e-6)
            out[i, j] = float(np.sum(w * col[obs_idx[order]]) / np.sum(w))
    return out


# ----------------------------------------------------------------------------
# 迭代 SVD 矩阵补全（SoftImpute）
# ----------------------------------------------------------------------------


def fill_itersvd(x: np.ndarray, rank: int = 10, n_iter: int = 60,
                 tol: float = 1e-6) -> np.ndarray:
    """迭代软阈值 SVD 补全（Mazumder et al., SoftImpute 的简化实现）。"""
    out = fill_mean(x)
    obs = ~np.isnan(x)
    if obs.sum() == 0:
        return out
    lam = 0.0
    prev = out.copy()
    for it in range(n_iter):
        u, s, vt = np.linalg.svd(out, full_matrices=False)
        if it == 0:
            # 以最大奇异值的一小部分作为软阈值，抑制噪声
            lam = 0.05 * float(s[0])
        s_shrink = np.maximum(s - lam, 0.0)
        low = (u * s_shrink) @ vt
        out = np.where(obs, x, low)
        delta = float(np.linalg.norm(out - prev)) / (float(np.linalg.norm(prev)) + 1e-12)
        prev = out.copy()
        if delta < tol:
            break
    return out


# ----------------------------------------------------------------------------
# 延迟嵌入岭回归（动力学线性对照）
# ----------------------------------------------------------------------------


def fill_ridge_delay(x: np.ndarray, window: int = 12, ridge: float = 1e-3,
                     n_iter: int = 3) -> np.ndarray:
    """延迟嵌入 + 岭回归的一步预测迭代填充。

    对每个维度 d：用 [t-w+1 .. t] 的窗口（nan 记 0，附观测指示）预测 t+1，
    先用线性插值初始化，再迭代用回归结果替换缺失点。
    """
    out = fill_linear(x)
    t, d = x.shape
    obs = ~np.isnan(x)
    if window >= t:
        window = max(2, t // 4)
    for _ in range(n_iter):
        # 构造设计矩阵：过去 window 步（含观测指示）
        n = t - window
        if n <= 20:
            break
        feats = np.empty((n, 2 * window * d), dtype=np.float64)
        for w in range(window):
            feats[:, w * d:(w + 1) * d] = out[w:w + n]
            feats[:, (window + w) * d:(window + w + 1) * d] = \
                obs[w:w + n].astype(np.float64)
        upd = out.copy()
        for j in range(d):
            y = out[window:, j]
            y_obs = obs[window:, j]
            if y_obs.sum() < 30:
                continue
            a = feats[y_obs]
            b = y[y_obs]
            g = a.T @ a + ridge * np.eye(a.shape[1]) * max(1.0, n / 100.0)
            try:
                coef = np.linalg.solve(g, a.T @ b)
            except np.linalg.LinAlgError:
                continue
            pred = feats @ coef
            upd[window:, j] = np.where(y_obs, y, pred)
            # 边界段用插值结果
        out = upd
    return out


# ----------------------------------------------------------------------------
# 统一调用
# ----------------------------------------------------------------------------


def run_baseline(name: str, x_obs: np.ndarray, seed: int = 0):
    """返回 (估计矩阵, 耗时秒)。"""
    with Timer() as tm:
        if name == "zero":
            est = fill_zero(x_obs)
        elif name == "mean":
            est = fill_mean(x_obs)
        elif name == "linear":
            est = fill_linear(x_obs)
        elif name == "knn":
            est = fill_knn(x_obs)
        elif name == "itersvd":
            est = fill_itersvd(x_obs)
        elif name == "ridge_delay":
            est = fill_ridge_delay(x_obs)
        else:
            raise KeyError(f"未知基线 {name}")
    return est, tm.elapsed


BASELINE_LABELS = {
    "zero": "零填充",
    "mean": "均值填充",
    "linear": "线性插值",
    "knn": "时间 k-NN 填充",
    "itersvd": "迭代 SVD 补全",
    "ridge_delay": "延迟嵌入岭回归",
}
