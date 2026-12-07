"""复现 Piao et al. (2023, Nature Machine Intelligence) 自适应信息动力学模型。

模型核心（对应论文 Equation 1-3, 8 与 Methods）：
- 话题数 N；每个用户有内在偏好 x_i ~ Dirichlet(μ) 与算法观测偏好 u_i。
- 相似度匹配（Boltzmann/softmax 推荐概率，β 控制匹配强度）：
    P_{ik} = exp(β·θ(u_i, v_k)) / Σ_j exp(β·θ(u_i, v_j))        (Eq.3)
- 用户反馈：接受概率 π(x_i,k) = x_i^{(k)}；正反馈集合 R+ 与负反馈 R-。
- 算法更新观测偏好（Langevin 方程, Eq.2, Minimal model F = u_i - v_k）：
    du_i = γ+ Σ_{k∈R+} F(u_i,v_k) + γ- Σ_{k∈R-} F(u_i,v_k) + σ dW_t
- 相对信息熵 s = 推荐话题分布熵 / 内在偏好熵 s*（用于判定 IC 状态）。
- 三态判定（Eq.8）：diversification s>=1 / partial IC 0.5<=s<=1 / deep IC s<0.5。
"""
from __future__ import annotations

import numpy as np

N_TOPICS_VIDEO = 20
N_TOPICS_NEWS = 14


# ---------------------------------------------------------------------------
# 数据生成
# ---------------------------------------------------------------------------
def global_popularity(n_topics: int, rng: np.random.Generator,
                      alpha: float = 0.8) -> np.ndarray:
    """话题全局流行度 μ：幂律衰减并归一化为概率向量。"""
    k = np.arange(1, n_topics + 1, dtype=float)
    w = k ** (-alpha)
    w = w / w.sum()
    return w


def make_user_prefs(n_users: int, n_topics: int, mu: np.ndarray,
                    rng: np.random.Generator, scale: float = 40.0):
    """用户内在偏好 x_i 与初始观测偏好 u_i（均采样自 Dirichlet(μ*scale)）。"""
    conc = mu * scale
    x = rng.dirichlet(conc, size=n_users)
    u = rng.dirichlet(conc, size=n_users)
    return x, u


def make_items(n_topics: int, n_items_per_topic: int,
               rng: np.random.Generator) -> np.ndarray:
    """物品池：每个物品 one-hot 编码其话题归属（Eq.3 中 i_k 为单话题向量）。"""
    n = n_topics * n_items_per_topic
    items = np.zeros((n, n_topics), dtype=float)
    for j in range(n_topics):
        items[j * n_items_per_topic:(j + 1) * n_items_per_topic, j] = 1.0
    return items


def entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 1e-12, None)
    p = p / p.sum() if p.sum() > 0 else p
    return float(-(p * np.log(p)).sum())


def relative_entropy(u: np.ndarray, x: np.ndarray,
                     topics: np.ndarray) -> np.ndarray:
    """每个用户的相对信息熵 s = 推荐话题分布熵 / 内在偏好熵 s*。"""
    s_rec = np.array([entropy(tp) for tp in topics])
    s_int = np.array([entropy(xi) for xi in x])
    return s_rec / np.maximum(s_int, 1e-12)


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------
class AdaptiveInfoModel:
    """自适应信息动力学最小实现（Minimal model）。"""

    def __init__(self, n_topics: int = N_TOPICS_VIDEO, n_users: int = 200,
                 n_items_per_topic: int = 50, n_rec: int = 40,
                 beta: float = 4.0, gamma_pos: float = 1.0,
                 gamma_neg: float = -0.3, sigma: float = 0.04,
                 dt: float = 0.1, seed: int = 0):
        self.n_topics = n_topics
        self.n_users = n_users
        self.n_rec = n_rec
        self.beta = beta
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.gamma_neg_abs = abs(gamma_neg)
        self.sigma = sigma
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.mu = global_popularity(n_topics, self.rng)
        self.x, self.u = make_user_prefs(n_users, n_topics, self.mu, self.rng)
        self.items = make_items(n_topics, n_items_per_topic, self.rng)

    # -- 推荐（softmax/Boltzmann 匹配） ------------------------------------
    def recommend(self, u: np.ndarray) -> np.ndarray:
        """为每个用户从物品池中按 β 匹配概率采样 n_rec 个推荐物品。

        返回 (n_users, n_rec) 的物品索引。
        """
        # 相似度 θ(u_i, v_k) = u_i · v_k = u_i 在物品话题上的概率分量
        sim = u @ self.items.T                      # (U, M)
        logits = self.beta * sim
        # 为数值稳定：按行 softmax
        logits -= logits.max(axis=1, keepdims=True)
        prob = np.exp(logits)
        prob /= prob.sum(axis=1, keepdims=True)
        # 用无放回采样避免重复物品
        rec = np.stack([self.rng.choice(self.items.shape[0], self.n_rec,
                                        replace=False, p=prob[i])
                        for i in range(u.shape[0])])
        return rec

    def _rec_topics(self, rec: np.ndarray) -> np.ndarray:
        """每个推荐物品所属话题 (U, n_rec)。"""
        return np.argmax(self.items[rec], axis=2)

    # -- 反馈 --------------------------------------------------------------
    def feedback(self, rec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """接受概率 π = x_i^{(k)}（物品 k 所属话题在用户内在偏好中的权重）。

        返回正反馈 mask 与负反馈 mask（形状同 rec）。
        """
        rec_topics = self._rec_topics(rec)          # (U, n_rec)
        probs = self.x[np.arange(self.n_users)[:, None], rec_topics]
        pos = self.rng.random(rec.shape) < probs
        neg = ~pos
        return pos, neg

    # -- 一步更新（Langevin, Eq.2 + Minimal F） ---------------------------
    def step(self):
        rec = self.recommend(self.u)
        pos, neg = self.feedback(rec)
        rec_topics = self._rec_topics(rec)          # (U, n_rec)
        upd = np.zeros_like(self.u)
        for i in range(self.n_users):
            rt = rec_topics[i]
            pt, nt = rt[pos[i]], rt[neg[i]]
            # 正反馈：把 u 推向正反馈物品的话题（γ+ >= 0）
            if pt.size:
                onehot = np.zeros(self.n_topics)
                np.add.at(onehot, pt, 1.0)
                upd[i] += self.gamma_pos * (onehot / pt.size - self.u[i])
            # 负反馈（γ- < 0）：把 u 推离负反馈物品的话题。
            # 实现为按比例削减负反馈话题的权重，从而把概率质量
            # 重新分配给其它话题，扩大信息多样性（对应论文 Fig.3）。
            if nt.size:
                # 负反馈话题的当前权重
                w = np.bincount(nt, minlength=self.n_topics).astype(float)
                w = w / max(w.sum(), 1e-12)
                upd[i] -= self.gamma_neg_abs * (w * self.u[i])  # 削减
        # 探索：Wiener 过程
        noise = self.rng.normal(0.0, self.sigma, size=self.u.shape)
        self.u = self.u + self.dt * upd + np.sqrt(self.dt) * noise
        # 投影回概率单纯形（保非负、和为 1）
        self.u = np.clip(self.u, 0.0, None)
        self.u /= self.u.sum(axis=1, keepdims=True) + 1e-12
        return rec

    def run(self, n_steps: int = 500, record_every: int = 1):
        """运行 n_steps 步，返回 (时间序列相对熵 s[t], 推荐话题序列)。"""
        s_hist = []
        topics_hist = []
        for t in range(n_steps):
            rec = self.step()
            rec_topics = self._rec_topics(rec)      # (U, n_rec)
            if t % record_every == 0:
                s = relative_entropy(self.u, self.x,
                                     _topics_probs(rec_topics, self.n_topics))
                s_hist.append(s)
                topics_hist.append(rec_topics)
        return np.array(s_hist), np.array(topics_hist)


def _topics_probs(rec_topics: np.ndarray, n_topics: int) -> np.ndarray:
    """把每个用户的推荐话题计数归一化为概率向量 (U, N)。"""
    U, R = rec_topics.shape
    probs = np.zeros((U, n_topics))
    for i in range(U):
        np.add.at(probs[i], rec_topics[i], 1.0)
    probs /= probs.sum(axis=1, keepdims=True) + 1e-12
    return probs


# ---------------------------------------------------------------------------
# 三态判定 (Eq.8)
# ---------------------------------------------------------------------------
def classify_state(s_values: np.ndarray) -> np.ndarray:
    """按 Eq.8 判定每个用户所属状态：0=diversification, 1=partial IC, 2=deep IC。"""
    out = np.empty(len(s_values), dtype=int)
    for i, s in enumerate(s_values):
        if s >= 1.0:
            out[i] = 0
        elif s >= 0.5:
            out[i] = 1
        else:
            out[i] = 2
    return out


def state_names():
    return ["Diversification", "Partial IC", "Deep IC"]
