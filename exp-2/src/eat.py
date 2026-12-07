"""改进方法：熵感知自适应调节（Entropy-aware Adaptive Tuning, EAT）。

动机：原文模型（AdaptiveInfoModel）中 β、γ⁺、γ⁻、σ 均为固定常数，
算法对每个用户的实时信息状态无感知，一旦用户滑入信息茧房便无法自动纠正。

改进核心（对应报告"改进的推荐算法"部分）：
    在每个时间步，实时计算每个用户的相对信息熵 s_i(t)；
    当 s_i(t) 低于阈值 s_thr（判定已陷入茧房）时，对该用户动态增强
    负反馈利用（提高 |γ⁻|）并提高自我探索强度（提高 σ），从而把用户
    主动拉出茧房；当用户恢复多样态（s_i >= s_thr）后，参数自动回落。

实现：继承 AdaptiveInfoModel，重写 step()，加入按用户的自适应增益。
其余机制（softmax 匹配、Dirichlet 偏好、Langevin 更新、熵度量、三态判定）
与原文完全一致，保证对比的公平性——仅多出"自适应的反馈/探索增益"。
"""
from __future__ import annotations

import numpy as np

from .model import (AdaptiveInfoModel, entropy, relative_entropy,
                    _topics_probs)


class EATAdaptiveModel(AdaptiveInfoModel):
    """熵感知自适应调节模型（本文改进）。"""

    def __init__(self, s_thr: float = 0.9, boost_neg: float = 2.0,
                 boost_sigma: float = 2.5, **kw):
        super().__init__(**kw)
        self.s_thr = s_thr            # 茧房判定阈值（相对熵）
        self.boost_neg = boost_neg    # 负反馈利用率提升倍数
        self.boost_sigma = boost_sigma  # 探索强度提升倍数
        self.base_gamma_neg = self.gamma_neg_abs
        self.base_sigma = self.sigma

    # 计算当前每个用户的相对熵（复用 base 的熵函数）
    def _user_relative_entropy(self, rec_topics):
        return relative_entropy(self.u, self.x,
                                _topics_probs(rec_topics, self.n_topics))

    def step(self):
        rec = self.recommend(self.u)
        pos, neg = self.feedback(rec)
        rec_topics = self._rec_topics(rec)          # (U, n_rec)

        # 实时熵感知：每个用户的当前相对信息熵
        s_i = self._user_relative_entropy(rec_topics)
        trapped = s_i < self.s_thr                  # (U,) 是否陷入茧房

        # 按用户自适应参数：陷入茧房的用户获得负反馈/探索增益
        gamma_neg_i = np.where(trapped, self.base_gamma_neg * self.boost_neg,
                               self.base_gamma_neg)
        sigma_i = np.where(trapped, self.base_sigma * self.boost_sigma,
                           self.base_sigma)

        upd = np.zeros_like(self.u)
        for i in range(self.n_users):
            rt = rec_topics[i]
            pt, nt = rt[pos[i]], rt[neg[i]]
            # 正反馈（不变）
            if pt.size:
                onehot = np.zeros(self.n_topics)
                np.add.at(onehot, pt, 1.0)
                upd[i] += self.gamma_pos * (onehot / pt.size - self.u[i])
            # 负反馈（自适应增强）
            if nt.size:
                w = np.bincount(nt, minlength=self.n_topics).astype(float)
                w = w / max(w.sum(), 1e-12)
                upd[i] -= gamma_neg_i[i] * (w * self.u[i])
        # 探索（自适应增强）
        noise = self.rng.normal(0.0, sigma_i[:, None], size=self.u.shape)
        self.u = self.u + self.dt * upd + np.sqrt(self.dt) * noise
        self.u = np.clip(self.u, 0.0, None)
        self.u /= self.u.sum(axis=1, keepdims=True) + 1e-12
        # 记录平均自适应参数（供报告使用）
        self._last_trapped = trapped
        self._last_boosted = float(np.mean(trapped))
        return rec

    def run(self, n_steps=500, record_every=1):
        s_hist, topics_hist, trap_hist = [], [], []
        for t in range(n_steps):
            rec = self.step()
            rec_topics = self._rec_topics(rec)
            if t % record_every == 0:
                s = relative_entropy(self.u, self.x,
                                     _topics_probs(rec_topics, self.n_topics))
                s_hist.append(s)
                topics_hist.append(rec_topics)
                trap_hist.append(float(self._last_trapped.mean()))
        return (np.array(s_hist), np.array(topics_hist), np.array(trap_hist))


# 兼容接口：与基类 run 返回一致（前两项）
def run_eat(users=200, steps=500, **kw):
    m = EATAdaptiveModel(n_users=users, **kw)
    s_hist, topics_hist, _ = m.run(n_steps=steps)
    return m, s_hist, topics_hist
