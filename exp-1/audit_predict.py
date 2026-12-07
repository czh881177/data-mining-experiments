"""隔离 predict 路径：对比"每窗口末端估计直接取值"与"重叠窗口平均"的差异。"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, ".")

from src import missing, systems  # noqa: E402
from src.fprm import FPRM, lag_embed  # noqa: E402
from src.utils import Standardizer  # noqa: E402

traj, _ = systems.generate_system("lorenz96", n_steps=900 + 300 + 500, seed=7)
traj = traj[500:]
train = traj[:900]
ktr = missing.make_missing(train, "block", 0.7, seed=100)
xo_tr = missing.apply_missing(train, ktr)
std = Standardizer().fit(xo_tr, ktr)
z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))

m = FPRM(window=24, latent=32, hidden=128, epochs=40, batch=256, seed=0,
         n_view_train=4, n_view_pred=2)
m.fit(z_tr, ktr)

miss = ~ktr
w = m.window

rng = np.random.default_rng(m.seed + 20240)
feats, _, _ = m._make_views(z_tr, ktr, 1, rng, train=False)
feat = feats[0]
coeffs, windows = m._forward_chunks(feat)
est_last = windows[:, -1, :]                 # (N, D) 每个窗口末端估计
print("窗口数 N =", est_last.shape[0], " 序列长度 T =", z_tr.shape[0])

# --- 方案 A：简单对齐（窗口 k 的末端 = 时刻 k+W-1） ---
predA = np.full_like(z_tr, np.nan)
predA[w - 1:] = est_last
errA = (predA - z_tr)[miss]
print(f"A 直接对齐           : M_RMSE={np.sqrt(np.nanmean(errA**2)):.4f}")

# --- 方案 B：重叠窗口平均（当前 predict 的做法）---
acc = np.zeros_like(z_tr)
cnt = np.zeros((z_tr.shape[0], 1))
acc[w - 1:] += est_last
cnt[w - 1:] += 1.0
predB = acc / np.maximum(cnt, 1e-9)
errB = (predB - z_tr)[miss]
print(f"B 重叠平均(当前)     : M_RMSE={np.sqrt(np.mean(errB**2)):.4f}")

# --- 方案 C：用窗口末端**之前**各时刻的估计（即 windows 的最后一行对齐是否存在 off-by-one）---
predC = np.full_like(z_tr, np.nan)
predC[w - 1:] = windows[:, -1, :]
errC = (predC - z_tr)[miss]
print(f"C 与 A 相同? {np.allclose(np.nan_to_num(predA), np.nan_to_num(predC))}")

# --- 诊断：模型对"被掩码（未插值）"位置的输出是否合理 ---
# 取一个 batch，比较模型输出与真值在掩码位的相关性
print(f"\n模型输出统计: mean={est_last.mean():+.4f} std={est_last.std():.4f}")
print(f"真值统计    : mean={z_tr[w-1:].mean():+.4f} std={z_tr[w-1:].std():.4f}")
print(f"直接猜0     : M_RMSE={np.sqrt(np.mean(z_tr[miss]**2)):.4f}")
corr = np.corrcoef(est_last.ravel(), z_tr[w - 1:].ravel())[0, 1]
print(f"窗口末端估计与真值的相关 = {corr:.4f}")
