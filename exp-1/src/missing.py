"""缺失机制：随机点缺失、块缺失、整维缺失。

mask[t, d] = True 表示该位置"被观测到"；False 表示缺失。
"""
from __future__ import annotations

import numpy as np


def random_point_missing(t: int, d: int, rate: float,
                         rng: np.random.Generator) -> np.ndarray:
    """逐元素独立伯努利缺失（MCAR）。"""
    keep = rng.random((t, d)) >= rate
    return keep


def block_missing(t: int, d: int, rate: float, rng: np.random.Generator,
                  min_len: int = 5, max_len: int = 20) -> np.ndarray:
    """时间维连续块缺失：每个维度上随机撒若干段连续缺口，直到达到目标比例。

    模拟传感器长时间掉线，是原文强调的"极端缺失"场景。
    """
    keep = np.ones((t, d), dtype=bool)
    for j in range(d):
        missing = 0
        target = rate * t
        guard = 0
        while missing < target and guard < 10 * t:
            guard += 1
            ln = int(rng.integers(min_len, max_len + 1))
            if t - ln <= 0:
                break
            s = int(rng.integers(0, t - ln))
            seg = keep[s:s + ln, j]
            newly = int(np.sum(seg))
            if newly == 0:
                continue
            keep[s:s + ln, j] = False
            missing += newly
    return keep


def dimension_missing(t: int, d: int, rate: float,
                      rng: np.random.Generator) -> np.ndarray:
    """整维缺失：随机挑选约 rate 比例的维度完全观测不到。

    对应原文"只有部分观测变量可见"的极端情形。
    """
    n_missing = int(round(rate * d))
    n_missing = min(max(n_missing, 0), d)
    keep = np.ones((t, d), dtype=bool)
    if n_missing == 0:
        return keep
    idx = rng.choice(d, size=n_missing, replace=False)
    keep[:, idx] = False
    return keep


MECHANISMS = {
    "point": random_point_missing,
    "block": block_missing,
    "dim": dimension_missing,
}

MECHANISM_LABELS = {
    "point": "随机点缺失 (MCAR)",
    "block": "连续块缺失",
    "dim": "整维缺失 (structural)",
}


def make_missing(traj: np.ndarray, mechanism: str, rate: float,
                 seed: int) -> np.ndarray:
    """按指定机制与比例生成观测掩码。"""
    if mechanism not in MECHANISMS:
        raise KeyError(f"未知缺失机制 {mechanism}，可选 {list(MECHANISMS)}")
    rng = np.random.default_rng(seed)
    traj = np.asarray(traj)
    t, d = traj.shape
    return MECHANISMS[mechanism](t, d, rate, rng)


def apply_missing(traj: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """把缺失位置置为 nan（作为下游算法的统一输入格式）。"""
    out = np.array(traj, dtype=np.float64, copy=True)
    out[~keep] = np.nan
    return out


def observed_fraction(keep: np.ndarray) -> float:
    return float(np.mean(keep))
