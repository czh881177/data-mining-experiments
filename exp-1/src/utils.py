"""通用工具：随机种子、标准化、权重初始化、Adam 优化器、计时。

本模块不依赖 scipy / torch，仅使用 numpy 实现。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------
# 随机性
# ----------------------------------------------------------------------------


def set_seed(seed: int) -> np.random.Generator:
    """固定全局与局部随机种子，返回一个独立的 Generator。"""
    np.random.seed(seed)
    return np.random.default_rng(seed)


# ----------------------------------------------------------------------------
# 标准化
# ----------------------------------------------------------------------------


@dataclass
class Standardizer:
    """按维度做 z-score 标准化。仅在"观测到的"数据上统计，模拟真实场景。"""

    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def fit(self, x: np.ndarray, mask: np.ndarray | None = None) -> "Standardizer":
        """x: (T, D)；mask: (T, D)，1 表示观测到。"""
        if mask is None:
            mask = np.ones_like(x, dtype=bool)
        else:
            mask = mask.astype(bool)
        cnt = mask.sum(axis=0)
        cnt_safe = np.maximum(cnt, 1)
        mean = np.where(mask, x, 0.0).sum(axis=0) / cnt_safe
        var = np.where(mask, (x - mean) ** 2, 0.0).sum(axis=0) / cnt_safe
        std = np.sqrt(np.maximum(var, 1e-12))
        # 若某维度完全缺失，则退化为 0/1，避免除零
        std = np.where(cnt > 0, std, 1.0)
        self.mean_ = mean
        self.std_ = std
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return z * self.std_ + self.mean_


# ----------------------------------------------------------------------------
# 参数初始化
# ----------------------------------------------------------------------------


def init_linear(rng: np.random.Generator, n_in: int, n_out: int, gain: float = 1.0):
    """He 风格初始化，返回 (W, b)。W: (n_in, n_out)。"""
    limit = gain * np.sqrt(2.0 / max(n_in, 1))
    w = rng.normal(0.0, limit, size=(n_in, n_out))
    b = np.zeros(n_out)
    return w, b


# ----------------------------------------------------------------------------
# Adam 优化器
# ----------------------------------------------------------------------------


class Adam:
    """对一组 numpy 数组做 Adam 更新（含可选 weight decay 与梯度裁剪）。"""

    def __init__(self, params: dict[str, np.ndarray], lr: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8,
                 weight_decay: float = 0.0, clip: float | None = 5.0):
        self.params = params                      # 引用，原地更新
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.clip = clip
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads: dict[str, np.ndarray]) -> float:
        """执行一步更新，返回裁剪前的全局梯度范数（用于监控）。"""
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        # 全局梯度范数
        sq = 0.0
        for g in grads.values():
            sq += float(np.sum(g * g))
        gnorm = float(np.sqrt(sq))
        scale = 1.0
        if self.clip is not None and gnorm > self.clip:
            scale = self.clip / (gnorm + 1e-12)
        for k, p in self.params.items():
            g = grads[k] * scale
            if self.weight_decay:
                g = g + self.weight_decay * p
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)
        return gnorm


# ----------------------------------------------------------------------------
# 计时器
# ----------------------------------------------------------------------------


@dataclass
class Timer:
    """上下文计时器：with Timer() as t: ...  然后 t.elapsed。"""

    elapsed: float = field(default=0.0, init=False)
    _t0: float = field(default=0.0, init=False, repr=False)

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._t0
