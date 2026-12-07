"""合成动力系统数据生成。

对应原文使用的三类基准系统：
  * 3 维 Lorenz63 系統（多尺度、混沌）
  * 高维耦合 Lorenz96 系统（原文的 high-dimensional Lorenz，可扩展到 120 维）
  * 高维耦合 Rössler 环（原文的 120D Rössler）

说明：原文的 "120D Lorenz" 在文献中通常指 Lorenz96（亦称 Lorenz-96），
其每个分量与相邻分量耦合，维数可任意扩展，是缺失数据恢复领域的高维基准。

积分采用经典 RK4，固定步长，保证可复现。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------------
# 向量场
# ----------------------------------------------------------------------------


def lorenz63_rhs(x: np.ndarray, sigma: float = 10.0, rho: float = 28.0,
                 beta: float = 8.0 / 3.0) -> np.ndarray:
    """经典 Lorenz63 向量场，x: (..., 3)。"""
    a, b, c = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([
        sigma * (b - a),
        a * (rho - c) - b,
        a * b - beta * c,
    ], axis=-1)


def lorenz96_rhs(x: np.ndarray, f: float = 8.0) -> np.ndarray:
    """Lorenz96 向量场，x: (..., D)。周期边界，F 为强迫项。"""
    xm1 = np.roll(x, 1, axis=-1)     # x_{i-1}
    xm2 = np.roll(x, 2, axis=-1)     # x_{i-2}
    xp1 = np.roll(x, -1, axis=-1)    # x_{i+1}
    return (xp1 - xm2) * xm1 - x + f


def rossler_ring_rhs(x: np.ndarray, a: float = 0.2, b: float = 0.2,
                     c: float = 5.7, k: float = 0.25) -> np.ndarray:
    """Rössler 环：N 个 Rössler 振子按扩散耦合连成环。

    x 形状 (..., 3N)，按 [x0,y0,z0, x1,y1,z1, ...] 排列。
    """
    n = x.shape[-1] // 3
    v = x.reshape(*x.shape[:-1], n, 3)
    x0, y0, z0 = v[..., 0], v[..., 1], v[..., 2]
    # 环上相邻振子的 x 分量扩散耦合
    xn = np.roll(x0, -1, axis=-1)
    xp = np.roll(x0, 1, axis=-1)
    dx = -y0 - z0 + k * (xn + xp - 2.0 * x0)
    dy = x0 + a * y0
    dz = b + z0 * (x0 - c)
    return np.stack([dx, dy, dz], axis=-1).reshape(*x.shape)


# ----------------------------------------------------------------------------
# RK4 积分
# ----------------------------------------------------------------------------


def integrate(rhs, x0: np.ndarray, n_steps: int, dt: float,
              n_transient: int = 2000) -> np.ndarray:
    """用 RK4 从 x0 积分 n_steps 步（丢弃 n_transient 步暂态）。

    返回 (n_steps, D)。
    """
    x = np.asarray(x0, dtype=np.float64).copy()
    for _ in range(n_transient):
        k1 = rhs(x)
        k2 = rhs(x + 0.5 * dt * k1)
        k3 = rhs(x + 0.5 * dt * k2)
        k4 = rhs(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    out = np.empty((n_steps, x.shape[0]), dtype=np.float64)
    for t in range(n_steps):
        out[t] = x
        k1 = rhs(x)
        k2 = rhs(x + 0.5 * dt * k1)
        k3 = rhs(x + 0.5 * dt * k2)
        k4 = rhs(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return out


# ----------------------------------------------------------------------------
# 系统注册表
# ----------------------------------------------------------------------------


@dataclass
class SystemSpec:
    name: str
    dim: int
    dt: float
    desc: str


SYSTEMS: dict[str, SystemSpec] = {
    "lorenz63": SystemSpec("lorenz63", 3, 0.01,
                           "3 维经典 Lorenz63 混沌系统 (σ=10, ρ=28, β=8/3)"),
    "lorenz96": SystemSpec("lorenz96", 20, 0.01,
                           "20 维 Lorenz96 高维耦合系统 (F=8)"),
    "lorenz96_hi": SystemSpec("lorenz96_hi", 40, 0.01,
                              "40 维 Lorenz96 高维耦合系统 (F=8)"),
    # Rössler 环的维数必须是 3 的整数倍：21 维 = 7 个振子，60 维 = 20 个振子
    "rossler21": SystemSpec("rossler21", 21, 0.02,
                            "21 维 Rössler 耦合环 (7 振子, a=b=0.2, c=5.7, k=0.25)"),
    "rossler60": SystemSpec("rossler60", 60, 0.02,
                            "60 维 Rössler 耦合环 (20 振子, a=b=0.2, c=5.7, k=0.25)"),
}


def generate_system(key: str, n_steps: int, seed: int = 0,
                    n_transient: int = 3000) -> tuple[np.ndarray, SystemSpec]:
    """生成指定系统的轨迹，返回 (traj (n_steps, D), spec)。"""
    if key not in SYSTEMS:
        raise KeyError(f"未知系统 {key}，可选：{list(SYSTEMS)}")
    spec = SYSTEMS[key]
    rng = np.random.default_rng(seed)
    d = spec.dim

    if key == "lorenz63":
        x0 = np.array([1.0, 1.0, 1.0]) + 0.1 * rng.standard_normal(3)
        rhs = lorenz63_rhs
    elif key.startswith("lorenz96"):
        # Lorenz96 的经典初值：F + 小幅扰动
        x0 = 8.0 + 0.5 * rng.standard_normal(d)
        rhs = lorenz96_rhs
    else:  # Rössler 环
        x0 = 0.5 * rng.standard_normal(d)
        rhs = rossler_ring_rhs

    traj = integrate(rhs, x0, n_steps=n_steps, dt=spec.dt,
                     n_transient=n_transient)
    return traj, spec


def system_dimensionality(key: str) -> int:
    return SYSTEMS[key].dim
