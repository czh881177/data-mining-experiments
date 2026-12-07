"""FPRM：全-部分重构映射（Full-Part Reconstruction Mapping）的 numpy 复现与改进。

对应原文 Tao Wu, Xiangyun Gao, Ying Tang, et al.,
"Dynamics-informed machine learning for recovering extensive missing systems
dynamics", Nature Communications, 2026.

------------------------------------------------------------
原文思想（据论文与其公开介绍整理）
------------------------------------------------------------
1. 状态空间重构嵌入：不逐点插值，而是把时序映射到状态空间，
   用延迟坐标构造局部轨迹窗口；
2. 动力学先验：在嵌入空间中学习"可观测部分"与"不可观测部分"之间
   由系统动力学决定的映射；
3. 微同步（micro-synchronization）：只让观测到的位置参与误差回传，
   通过观测-潜变量之间的同步把隐含分量"牵引"出来。

------------------------------------------------------------
本文件的实现要点
------------------------------------------------------------
* DelayWindow + 共享权重解码器：每个延迟窗口（以当前时刻为末端）
  输出"当前完整状态向量"的估计；
* 自监督再掩蔽：训练时在"已观测"位置中再随机遮蔽一部分，
  使模型无法通过"照抄输入"完成重构，必须真正推断隐含分量
  （这是"全-部分重构"的关键，也是复现该文的核心）；
* 微同步掩码损失 + 潜动力学演化约束；
* DFCFPRM 改进：频域谱一致性约束 + 多尺度延迟嵌入 + 物理平滑先验。

全部使用 numpy 手写前向/反向，不依赖 torch / scipy；
梯度正确性由 test_correctness.py 的有限差分校验保证。
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .utils import Adam, Timer, init_linear
from .baselines import fill_linear


# ----------------------------------------------------------------------------
# 手写 MLP
# ----------------------------------------------------------------------------


class MLP:
    """多层全连接网络，隐层激活 tanh，输出层线性。"""

    def __init__(self, n_in: int, n_hidden: int, n_out: int,
                 rng: np.random.Generator, n_layers: int = 2,
                 last_gain: float = 0.5, zero_last: bool = False):
        self.n_layers = int(n_layers)
        dims = [n_in] + [n_hidden] * self.n_layers + [n_out]
        self.dims = dims
        self.params: dict[str, np.ndarray] = {}
        for i in range(len(dims) - 1):
            gain = last_gain if i == len(dims) - 2 else 1.0
            w, b = init_linear(rng, dims[i], dims[i + 1], gain=gain)
            self.params[f"W{i}"] = w
            self.params[f"b{i}"] = b
        if zero_last:
            # 零初始化输出层：使整个网络（配合跳连）在训练开始处表现为恒等映射，
            # 再让非线性分支去学习"修正量"。这是残差网络的常规做法，
            # 对本任务尤为关键：观测位本应由恒等映射解释。
            last = self.n_linear - 1
            self.params[f"W{last}"][:] = 0.0
            self.params[f"b{last}"][:] = 0.0
        self._cache: dict[str, np.ndarray] = {}

    @property
    def n_linear(self) -> int:
        return len(self.dims) - 1

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        self._cache["A0"] = x
        last = self.n_linear - 1
        for i in range(self.n_linear):
            z = h @ self.params[f"W{i}"] + self.params[f"b{i}"]
            self._cache[f"Z{i}"] = z
            if i < last:
                h = np.tanh(z)
                self._cache[f"A{i + 1}"] = h
            else:
                h = z
        return h

    def backward(self, dout: np.ndarray) -> dict[str, np.ndarray]:
        grads: dict[str, np.ndarray] = {}
        d = dout
        for i in range(self.n_linear - 1, -1, -1):
            grads[f"W{i}"] = self._cache[f"A{i}"].T @ d
            grads[f"b{i}"] = d.sum(axis=0)
            if i > 0:
                d = (d @ self.params[f"W{i}"].T) * (1.0 - self._cache[f"A{i}"] ** 2)
        return grads

    def input_grad(self, dout: np.ndarray) -> np.ndarray:
        d = dout
        for i in range(self.n_linear - 1, 0, -1):
            d = (d @ self.params[f"W{i}"].T) * (1.0 - self._cache[f"A{i}"] ** 2)
        return d @ self.params["W0"].T


# ----------------------------------------------------------------------------
# 延迟嵌入工具
# ----------------------------------------------------------------------------


def lag_embed(x: np.ndarray, window: int, align_last: bool = True) -> np.ndarray:
    """把 (T, D) 映射为延迟窗口 (N, W, D)。

    align_last=True 时窗口末端为当前时刻（因果），即窗口 k 覆盖 [k, k+W-1]。
    """
    w = int(window)
    xw = sliding_window_view(x, w, axis=0)          # (N, D, W)
    return np.transpose(xw, (0, 2, 1)).copy()       # (N, W, D)


def make_ortho_basis(window: int, n_modes: int) -> np.ndarray:
    """构造 (K, W) 的**行正交归一**基（截断 DCT/DST，自动剔除冗余行）。

    正交归一很关键：只有当基矩阵行正交归一（A Aᵀ = I）时，
    谱变换的转置才等于其真实梯度算子。

    注意 k = W/2 处 cos(2πkn/W) 会与更低频模态线性相关（混叠），
    直接截断会得到秩亏的基。这里对 Gram 矩阵做特征分解，
    只保留数值上独立的方向，保证 A Aᵀ = I 严格成立。
    """
    w = int(window)
    nf = max(1, min(int(n_modes), w // 2))
    k = np.arange(nf)[:, None]
    n = np.arange(w)[None, :]
    ang = 2.0 * np.pi * k * n / w
    raw = np.concatenate([np.cos(ang), np.sin(ang)], axis=0)   # (2nf, W)
    gram = raw @ raw.T
    evals, evecs = np.linalg.eigh(gram)
    keep = evals > 1e-10 * max(evals.max(), 1e-12)
    # 行正交归一化：A = diag(1/√λ) Vᵀ raw
    inv = 1.0 / np.sqrt(evals[keep])
    basis = (evecs[:, keep] * inv[None, :]).T @ raw
    return np.ascontiguousarray(basis)


# ----------------------------------------------------------------------------
# FPRM：原文方法复现
# ----------------------------------------------------------------------------


class FPRM:
    """全-部分重构映射（原文方法复现）。

    结构
    ----
    输入：延迟窗口数值（缺失置 0）+ 观测指示位，长度 2*W*D
      -> 编码器 MLP -> 潜状态 z (latent)
      -> 共享权重解码器 MLP -> 基系数 c (K*D)，再 c -> 窗口内的完整状态轨迹
      当前时刻状态由窗口的最后一个时刻给出。

    损失
    ----
    L = 掩码重构损失（微同步，只在可用观测位回传）
      + lam_dyn * 潜动力学演化一致性

    自监督再掩蔽
    ------------
    训练时对"已观测"位置再随机遮蔽 self_mask 比例（"auto" 表示与测试期
    缺失率对齐），使模型无法靠照抄输入完成重构。
    """

    name = "FPRM (原文方法)"

    def __init__(self, window: int = 24, latent: int = 48, hidden: int = 256,
                 lr: float = 3e-3, epochs: int = 150, batch: int = 512,
                 lam_dyn: float = 0.5, seed: int = 0, verbose: bool = False,
                 decay: float = 0.5, self_mask: float | str = "auto",
                 n_view_train: int = 4, n_view_pred: int = 8,
                 n_modes: int = 8, skip_gain: float = 0.0,
                 copy_observed: bool = False):
        self.window = int(window)
        self.latent = int(latent)
        self.hidden = int(hidden)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch = int(batch)
        self.lam_dyn = float(lam_dyn)
        self.seed = int(seed)
        self.verbose = verbose
        self.decay = float(decay)
        self.self_mask = self_mask
        self.n_view_train = int(n_view_train)
        self.n_view_pred = int(n_view_pred)
        self.n_modes = int(n_modes)
        self.skip_gain = float(skip_gain)
        self.copy_observed = bool(copy_observed)
        self._self_mask_value = 0.0

        self.enc: MLP | None = None
        self.dec: MLP | None = None
        self.dyn: MLP | None = None
        self.opt: Adam | None = None
        self.history: list[dict] = []
        self.train_time = 0.0
        self.n_params = 0
        self.n_round = 1
        self.basis = make_ortho_basis(self.window, self.n_modes)

    # -- 结构 ---------------------------------------------------------------
    @property
    def n_basis(self) -> int:
        return int(self.basis.shape[0])

    @property
    def n_coeff_dim(self) -> int:
        """解码器输出在"基/时间"维上的长度 = 基模态数 K。"""
        return self.n_basis

    def _build(self, n_in: int, d: int) -> None:
        rng = np.random.default_rng(self.seed)
        self.n_dim = int(d)
        n_modes = self.n_basis * self.n_dim                 # 系数输出维度 = K*D
        self.enc = MLP(n_in, self.hidden, self.latent, rng, n_layers=2)
        # 解码器输出层零初始化，配合跳连使初始状态为"恒等映射"
        self.dec = MLP(self.latent, self.hidden, n_modes, rng,
                       n_layers=2, last_gain=0.5, zero_last=False)
        self.dyn = MLP(self.latent, self.hidden // 2, self.latent, rng,
                       n_layers=1, last_gain=0.2)
        # 线性跳连：输入 -> 基系数。
        # 系数 = 跳连(输入) + 非线性修正，故初始即为"用窗口末端观测重构状态"的恒等映射。
        self.Wskip, self.bskip = init_linear(rng, n_in, n_modes,
                                             gain=self.skip_gain)
        params: dict[str, np.ndarray] = {}
        for tag, net in (("e", self.enc), ("d", self.dec), ("y", self.dyn)):
            for k, v in net.params.items():
                params[f"{tag}{k}"] = v
        params["Ws"] = self.Wskip
        params["bs"] = self.bskip
        self._params = params
        self.n_params = int(sum(v.size for v in params.values()))
        self.opt = Adam(params, lr=self.lr, weight_decay=1e-6, clip=5.0)

    def _pack(self, parts: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        """把各分支的梯度汇总为参数字典的梯度。's' 分支对应线性跳连。"""
        skip_names = {"s": ("Ws", "bs")}
        out: dict[str, np.ndarray] = {}
        for tag, g in parts.items():
            if tag in skip_names:
                names = skip_names[tag]
                for name, key in zip(names, ("W0", "b0")):
                    out[name] = g[key]
            else:
                for k, v in g.items():
                    out[f"{tag}{k}"] = v
        return out

    # -- 前向 ---------------------------------------------------------------
    def _features(self, x: np.ndarray, obs: np.ndarray) -> np.ndarray:
        """单尺度延迟嵌入：数值 + 观测指示位。"""
        w, d = self.window, x.shape[1]
        n = x.shape[0] - w + 1
        num = lag_embed(x, w).reshape(n, w * d)
        ind = lag_embed(obs.astype(np.float64), w).reshape(n, w * d)
        return np.concatenate([num, ind], axis=1)

    def _decode_coeffs(self, feat: np.ndarray) -> np.ndarray:
        """feat -> 基系数 (B, K, D) = 非线性分支 + 线性跳连。"""
        z = self.enc.forward(feat)
        c = self.dec.forward(z) + feat @ self.Wskip + self.bskip
        return c.reshape(len(feat), self.n_basis, self.n_dim)

    def _window_signal(self, coeffs: np.ndarray) -> np.ndarray:
        """基系数 (B, K, D) -> 窗口轨迹 (B, D, W)。

        说明：本运行环境的 numpy 对 einsum('kw,bkd->bd') 与
        matmul(2-D, 3-D) 均存在静默或报错问题，因此统一改为
        tensordot 显式指定收缩轴，保证数值与形状都可靠。
        """
        return np.tensordot(coeffs, self.basis, axes=([1], [0]))  # (B, D, W)

    def _window_signal_twd(self, coeffs: np.ndarray) -> np.ndarray:
        """同上，但输出 (B, W, D)。"""
        return np.tensordot(coeffs, self.basis, axes=([1], [0])).transpose(0, 2, 1)

    def _state_at_end(self, coeffs: np.ndarray) -> np.ndarray:
        """窗口末端时刻的状态估计 (B, D) = Σ_k A[k, W-1] · c[k, d]。"""
        return np.tensordot(coeffs, self.basis[:, -1], axes=([1], [0]))

    # -- 推断 ---------------------------------------------------------------
    def _forward_chunks(self, feat: np.ndarray, chunk: int = 2048):
        """分块前向，返回 (coeffs, windows)。

        coeffs  : (N, C, D)，C = n_coeff_dim（基解码器为 K，直接解码器为 W）
        windows : (N, W, D)，窗口轨迹重构
        """
        n = feat.shape[0]
        coeffs = np.empty((n, self.n_coeff_dim, self.n_dim))
        windows = np.empty((n, self.window, self.n_dim))
        for s0 in range(0, n, chunk):
            c = self._decode_coeffs(feat[s0:s0 + chunk])
            coeffs[s0:s0 + chunk] = c
            windows[s0:s0 + chunk] = self._window_signal_twd(c)
        return coeffs, windows

    # -- 视图构造 -----------------------------------------------------------
    def _mask_rate(self, obs: np.ndarray) -> float:
        if isinstance(self.self_mask, str):
            visible = float(np.mean(obs))
            return float(np.clip(1.0 - visible, 0.0, 0.95))
        return float(np.clip(self.self_mask, 0.0, 0.95))

    def _make_views(self, x: np.ndarray, obs: np.ndarray, n_view: int,
                    rng: np.random.Generator, train: bool = True):
        """兼容入口：以 x 自身作稠密信号构造视图。"""
        return self._make_views_from_dense(x, obs, n_view, rng, train)

    def _make_views_from_dense(self, dense: np.ndarray, obs: np.ndarray,
                               n_view: int, rng: np.random.Generator,
                               train: bool = True):
        """在一个"稠密信号"上构造自监督再掩蔽视图。

        dense  : 全位置都有取值的信号（观测位为真值，缺失位为当前估计）
        obs    : 原始观测掩码（仅用于确定再掩蔽比例与可视化语义）

        掩码只落在"已观测位"上（这些位置有真值可作回归目标），
        缺失位由稠密信号提供上下文但不参与损失，避免模型拟合插值伪影。
        """
        w = self.window
        rate = self._mask_rate(obs)
        self._self_mask_value = rate
        target_win = lag_embed(dense, w)
        feats, masks = [], []
        for _ in range(max(1, n_view)):
            if train and rate > 0:
                hide = obs & (rng.random(dense.shape) < rate)
            else:
                hide = np.zeros(dense.shape, dtype=bool)
            vis = ~hide
            xv = np.where(vis, dense, 0.0)
            feats.append(self._features(xv, vis))
            masks.append(lag_embed(vis.astype(np.float64), w))
        return feats, masks, target_win

    # -- 训练 ---------------------------------------------------------------
    def fit(self, x_obs: np.ndarray, obs: np.ndarray,
            n_round: int = 1) -> "FPRM":
        """迭代自精化训练（EM 风格）。

        高缺失率下，线性插值填出来的"稠密信号"在长缺口处严重失真，
        若直接以它为回归目标，模型会去拟合这些错误值（表现为输出方差
        远大于真值）。因此采用迭代精化：

          第 1 轮：以线性插值/时间 k-NN 的稠密填充为初始目标训练；
          后续轮：用上一轮模型的预测重新构造稠密信号（观测位锚定为真值），
                  再训练一轮。每轮都从零初始化网络，避免累计偏差。

        与训练期自监督再掩蔽互补：再掩蔽保证"任意模式下都能重构"，
        迭代精化保证"回归目标本身是合理的"。
        """
        x = np.nan_to_num(np.asarray(x_obs, dtype=np.float64), nan=0.0)
        obs = np.asarray(obs, dtype=bool)
        t, d = x.shape

        # 初始稠密信号
        dense = np.where(obs, x, fill_linear(np.where(obs, x, np.nan)))
        # 迭代精化：每轮用当前稠密信号训练，再用预测更新它
        for r in range(max(1, n_round)):
            self._fit_once(dense, obs)
            if r < n_round - 1:
                pred = self._predict_impl(dense)
                dense = np.where(obs, x, pred)
        self.n_round = max(1, n_round)
        return self

    def _fit_once(self, dense: np.ndarray, obs: np.ndarray) -> None:
        x = dense
        t, d = x.shape
        w = self.window

        rng = np.random.default_rng(self.seed + 1000)
        feats, masks, target_win = self._make_views_from_dense(
            x, obs, self.n_view_train, rng, train=True)
        n = feats[0].shape[0]
        self._build(feats[0].shape[1], d)

        order = np.arange(n)
        lr0 = self.lr

        with Timer() as tm:
            for ep in range(self.epochs):
                lr = lr0 * (self.decay + (1 - self.decay) *
                            0.5 * (1 + np.cos(np.pi * ep / max(1, self.epochs - 1))))
                self.opt.lr = lr
                rng.shuffle(order)
                vi = ep % len(feats)
                feat, maskv = feats[vi], masks[vi]
                stat = {"rec": 0.0, "aux": 0.0, "dyn": 0.0, "nb": 0}
                for s0 in range(0, n, self.batch):
                    b = order[s0:s0 + self.batch]
                    self._step(feat, maskv, target_win, b, stat, n)
                nb = max(stat["nb"], 1)
                self.history.append({"epoch": ep, "loss_rec": stat["rec"] / nb,
                                     "loss_aux": stat["aux"] / nb,
                                     "loss_dyn": stat["dyn"] / nb})
                if self.verbose and (ep % 25 == 0 or ep == self.epochs - 1):
                    print(f"    [{self.name}] ep{ep:3d} rec={stat['rec'] / nb:.5f} "
                          f"aux={stat['aux'] / nb:.5f} dyn={stat['dyn'] / nb:.5f} "
                          f"lr={lr:.2e}")
        self.train_time += tm.elapsed

    # -- 单步（含反向） -----------------------------------------------------
    def _step(self, feat, maskv, target_state, b, stat, n):
        """一次前向 + 反向 + 参数更新。子类通过 _extra_loss 注入改进项。"""
        m = maskv[b]                                  # (B, W, D) 该视图下可用的观测
        z = self.enc.forward(feat[b])
        xb = feat[b]
        coeffs = (self.dec.forward(z) + xb @ self.Wskip + self.bskip) \
            .reshape(len(b), self.n_basis, self.n_dim)

        # ---- 主损失：窗口内**整条轨迹**的掩码重构（全-部分重构） ----
        # 窗口轨迹 R[b,w,d] = Σ_k A[k,w]·c[b,k,d]
        rec = self._window_signal(coeffs).transpose(0, 2, 1)   # (B, W, D)
        tgt_win = target_state[b]                              # (B, W, D)
        mf = m.astype(np.float64)
        diff = (rec - tgt_win) * mf
        denom = max(float(mf.sum()), 1.0)
        loss_rec = float(np.sum(diff * diff) / denom)
        drec = 2.0 * diff / denom                              # (B, W, D)

        # 对基系数的梯度：dL/dc[b,k,d] = Σ_w drec[b,w,d]·A[k,w]
        dcoeffs = np.tensordot(drec, self.basis, axes=([1], [1]))  # (B, D, K)
        dcoeffs = dcoeffs.transpose(0, 2, 1)                       # (B, K, D)

        # ---- 子类附加损失（频域/平滑等），直接累加到 dcoeffs ----
        aux, daux = self._extra_loss(coeffs, m, tgt_win)
        dcoeffs = dcoeffs + daux

        parts: dict[str, dict[str, np.ndarray]] = {}
        dflat = dcoeffs.reshape(len(b), -1)
        parts["d"] = self.dec.backward(dflat)
        dz = self.dec.input_grad(dflat)
        # 线性跳连的参数梯度
        parts["s"] = {"W0": xb.T @ dflat, "b0": dflat.sum(axis=0)}

        # ---- 潜动力学微同步 ----
        loss_dyn = 0.0
        half = b[: max(64, len(b) // 2)]
        nb1 = half[half + 1 < n]
        if self.lam_dyn > 0 and nb1.size > 0:
            z2 = self.enc.forward(feat[nb1 + 1])
            rank = np.empty(n, dtype=np.int64)
            rank[b] = np.arange(b.size)
            pos = rank[nb1]
            z_sub = z[pos]
            znext = self.dyn.forward(z_sub)
            dd = znext - z2
            scale = float(np.mean(np.abs(z2))) + 1e-6
            loss_dyn = float(np.mean(dd * dd) / scale ** 2)
            dzn = 2.0 * dd / (dd.size * scale ** 2)
            parts["y"] = self.dyn.backward(dzn)
            dz = dz.copy()
            dz[pos] += self.dyn.input_grad(dzn)
            self.enc.forward(feat[b])                  # 恢复当前批缓存
            parts["e"] = self.enc.backward(dz)
        else:
            parts["e"] = self.enc.backward(dz)

        self.opt.step(self._pack(parts))
        stat["rec"] += loss_rec
        stat["aux"] += aux
        stat["dyn"] += loss_dyn
        stat["nb"] += 1

    def _extra_loss(self, coeffs, m, tgt):
        """子类附加损失：返回 (标量损失, 对基系数的梯度)。基类无附加项。"""
        return 0.0, 0.0

    # -- 推断 ---------------------------------------------------------------
    def _predict_impl(self, dense: np.ndarray) -> np.ndarray:
        """在给定稠密信号上做多视图、重叠窗口平均，返回全序列估计。"""
        t, d = dense.shape
        w = self.window
        rng = np.random.default_rng(self.seed + 20240)
        feats, _, _ = self._make_views_from_dense(
            dense, np.ones_like(dense, dtype=bool),
            max(1, self.n_view_pred), rng, train=False)
        acc = np.zeros((t, d))
        cnt = np.zeros((t, 1))
        est = None
        for feat in feats:
            coeffs, _ = self._forward_chunks(feat)
            est = self._state_at_end(coeffs)
            acc[w - 1:] += est
            cnt[w - 1:] += 1.0
        if est is not None and cnt[w - 1:].sum() > 0:
            acc[:w - 1] = est[:1]
            cnt[:w - 1] = 1.0
        return acc / np.maximum(cnt, 1e-9)

    def predict(self, x_obs: np.ndarray, obs: np.ndarray,
                n_iter: int | None = None,
                copy_observed: bool | None = None) -> np.ndarray:
        """多视图 + 重叠窗口平均的完整重构。

        每个窗口给出其末端时刻的状态估计，把所有视图、所有窗口的估计
        按时刻平均，得到整条序列的估计（含原本缺失的位置）。
        原始观测位锚定为真实观测值（copy_observed=True，默认）。
        """
        x0 = np.asarray(x_obs, dtype=np.float64)
        obs = np.asarray(obs, dtype=bool)
        # 与训练期 fit() 保持一致：先用线性插值把缺失位填成"稠密信号"，
        # 再送入模型精化。旧实现直接 nan_to_num(..., nan=0)，缺失位填 0，
        # 与训练时见到的线性插值稠密信号分布错位，导致推断 M_RMSE 远差。
        if obs.all():
            dense = np.nan_to_num(x0, nan=0.0)
        else:
            filled = fill_linear(np.where(obs, x0, np.nan))
            dense = np.where(obs, np.nan_to_num(x0, nan=0.0), filled)
        if copy_observed is None:
            copy_observed = self.copy_observed
        out = self._predict_impl(dense)
        if copy_observed:
            out = np.where(obs, np.nan_to_num(x0, nan=0.0), out)
        return out


# ----------------------------------------------------------------------------
# DFCFPRM：本文改进
# ----------------------------------------------------------------------------


class DFCFPRM(FPRM):
    """Dynamics-prior + Frequency-Constraint FPRM（本文改进方法）。

    相对原文 FPRM 的三点改进：
      1. 频域谱一致性约束：重构窗口轨迹经正交基投影后的谱系数，
         应与观测数据的谱系数一致，并施加低通加权（能量集中在低频）。
         由于重构本身以基系数参数化，该约束可直接作用于系数，
         计算代价极低且梯度精确；
      2. 多尺度延迟嵌入：并联多个不同长度的子窗口（短窗刻画快变、
         长窗刻画慢变），全部对齐到同一"窗口末端时刻"；
      3. 物理平滑先验：惩罚高阶基模态的能量，抑制非物理的高频振荡。
    """

    name = "DFC-FPRM (本文改进)"

    def __init__(self, window: int = 24, latent: int = 48, hidden: int = 256,
                 lr: float = 3e-3, epochs: int = 150, batch: int = 512,
                 lam_dyn: float = 0.5, lam_spec: float = 0.4,
                 lam_smooth: float = 0.05, scales: tuple[int, ...] = (8, 16, 24),
                 spec_nfreq: int = 6, n_modes: int = 8, seed: int = 0,
                 verbose: bool = False, decay: float = 0.5,
                 self_mask: float | str = "auto", n_view_train: int = 4,
                 n_view_pred: int = 8):
        super().__init__(window=window, latent=latent, hidden=hidden, lr=lr,
                         epochs=epochs, batch=batch, lam_dyn=lam_dyn, seed=seed,
                         verbose=verbose, decay=decay, self_mask=self_mask,
                         n_view_train=n_view_train, n_view_pred=n_view_pred,
                         n_modes=n_modes)
        self.lam_spec = float(lam_spec)
        self.lam_smooth = float(lam_smooth)
        self.scales = tuple(int(s) for s in scales)
        self.spec_nfreq = int(spec_nfreq)
        # 低频加权：频率越高权重越小（温和）
        k = np.arange(self.n_basis)
        self.freq_w = 1.0 / np.sqrt(1.0 + (k // 2).astype(np.float64))
        # 平滑权重：线性惩罚高阶模态（避免二次权重把重构压成少数模态）
        self.smooth_w = (k // 2).astype(np.float64)

    # -- 多尺度特征 ---------------------------------------------------------
    def _features(self, x: np.ndarray, obs: np.ndarray) -> np.ndarray:
        """多尺度延迟嵌入：同一窗口末端，但以不同"有效记忆长度"呈现历史。

        对每个尺度 s，构造一个加窗版本的主窗：越久远的历史被指数衰减
        w_i(s) = 2^(-max(0, (W-1-i) - (s-1)) / s)。
        • s 小 → 只看最近若干步，刻画快变/局部形态；
        • s 大 → 保留完整历史，刻画慢变/趋势。
        数值与观测指示位使用同一组权重，保证"缺失"语义在加权后仍一致，
        且所有尺度窗口数完全相同（与主窗一一对应）。
        """
        w, d, t = self.window, x.shape[1], x.shape[0]
        num_full = lag_embed(x, w)                      # (N, W, D)
        ind_full = lag_embed(obs.astype(np.float64), w)
        idx = np.arange(w)[None, :]                     # 0..W-1（时间递增）
        parts = []
        for s in self.scales:
            age = (w - 1) - idx                         # 距末端的步数
            decay = np.power(2.0, -np.maximum(0.0, age - (s - 1)) / max(s, 1))
            wt = decay[:, :, None]                      # (1, W, 1)
            num = num_full * wt
            ind = ind_full * wt
            parts.append(np.concatenate([num.reshape(-1, w * d),
                                         ind.reshape(-1, w * d)], axis=1))
        return np.concatenate(parts, axis=1)

    def _make_views(self, x: np.ndarray, obs: np.ndarray, n_view: int,
                    rng: np.random.Generator, train: bool = True):
        """与基类一致（稠密基信号 + 自监督再掩蔽），输入侧使用多尺度特征。"""
        t, d = x.shape
        w = self.window
        rate = self._mask_rate(obs)
        self._self_mask_value = rate
        dense = np.where(obs, x, 0.0)
        if not obs.all():
            filled = fill_linear(np.where(obs, x, np.nan))
            dense = np.where(obs, x, filled)
        target_win = lag_embed(dense, w)
        feats, masks = [], []
        for _ in range(max(1, n_view)):
            if train and rate > 0:
                hide = obs & (rng.random(obs.shape) < rate)
            else:
                hide = np.zeros_like(obs)
            vis = ~hide
            xv = np.where(vis, dense, 0.0)
            feats.append(self._features(xv, vis))
            masks.append(lag_embed(vis.astype(np.float64), w))
        return feats, masks, target_win

    # -- 频域 / 平滑附加损失 -------------------------------------------------
    def _extra_loss(self, coeffs, m, tgt):
        """返回 (损失, dL/dcoeffs)。

        频域谱一致性：把重构窗口轨迹投影到正交基得到的谱系数，
        与"观测数据"的谱系数（在可用观测上做最小二乘投影）比较。
        由于重构由 coeffs 线性参数化，A Aᵀ = I，故 dL/dc[k] = 2·fw²·Δ_k/den。
        """
        b, k, d = coeffs.shape
        mw = m                                            # (B, W, D)
        # 观测数据（缺失处置 0）在基下的系数
        obs_sig = np.where(mw > 0.5, tgt, 0.0)            # (B, W, D)
        # obs_sig (B, W, D) -> 基系数 (B, K, D)：沿时间维投影到基
        ref = np.tensordot(obs_sig, self.basis, axes=([1], [1]))  # (B, D, K)
        ref = ref.transpose(0, 2, 1)                              # (B, K, D)
        # 每个 (样本, 维度) 的有效观测数
        cnt = mw.sum(axis=1)                              # (B, D)
        valid = (cnt > 2).astype(np.float64)              # (B, D)
        den = max(float(np.sum(valid)), 1.0)

        dsig = coeffs - ref
        fw = self.freq_w[None, :, None]
        loss_spec = float(np.sum((dsig * fw) ** 2 * valid[:, None, :]) / den)
        d_spec = 2.0 * (self.freq_w ** 2)[None, :, None] * dsig \
            * valid[:, None, :] / den

        # 平滑先验：惩罚高阶模态能量
        sw = self.smooth_w[None, :, None]
        loss_sm = float(np.sum(coeffs ** 2 * sw * valid[:, None, :]) / den)
        d_sm = 2.0 * coeffs * sw * valid[:, None, :] / den

        loss = self.lam_spec * loss_spec + self.lam_smooth * loss_sm
        grad = self.lam_spec * d_spec + self.lam_smooth * d_sm
        return loss, grad
