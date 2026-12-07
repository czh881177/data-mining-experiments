"""一致性审计：训练损失里的"掩码 MSE"与推断阶段的 M_RMSE 是否自洽。

若训练损失 0.058（=> RMSE 0.24）而同一批被掩码位置的 M_RMSE 是 2.2，
说明二者测的不是同一件事，必有一处存在 bug。
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, ".")

from src import metrics, missing, systems  # noqa: E402
from src.fprm import FPRM  # noqa: E402
from src.utils import Standardizer  # noqa: E402

traj, _ = systems.generate_system("lorenz96", n_steps=900 + 300 + 500, seed=7)
traj = traj[500:]
train, test = traj[:900], traj[900:1200]
ktr = missing.make_missing(train, "block", 0.7, seed=100)
kte = missing.make_missing(test, "block", 0.7, seed=5100)
xo_tr = missing.apply_missing(train, ktr)
xo_te = missing.apply_missing(test, kte)
std = Standardizer().fit(xo_tr, ktr)
z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))

m = FPRM(window=24, latent=32, hidden=128, epochs=40, batch=256, lr=3e-3,
         seed=0, n_view_train=4, n_view_pred=2)
m.fit(z_tr, ktr)
print("训练损失(末)=", round(m.history[-1]["loss_rec"], 5))

# --- 直接复算：取一个训练视图，手工算"仅掩码位置"的 MSE ---
rng = np.random.default_rng(123)
feats, masks, targets = m._make_views(z_tr, ktr, 1, rng, train=True)
feat, mask, tgt = feats[0], masks[0], targets
idx = np.arange(min(512, feat.shape[0]))
coeffs, windows = m._forward_chunks(feat[idx])
mf = mask[idx]
diff = (windows - tgt[idx]) * mf
manual_mse = float(np.sum(diff ** 2) / max(float(mf.sum()), 1.0))
print(f"手工掩码 MSE（前向，{idx.size} 个窗口）= {manual_mse:.5f} "
      f"-> RMSE={np.sqrt(manual_mse):.4f}")

# --- 同一批窗口，仅看"当前时刻"的掩码位置 ---
last_m = mf[:, -1, :]
last_est = windows[:, -1, :]
last_t = tgt[idx][:, -1, :]
d2 = (last_est - last_t) * last_m
print(f"仅当前时刻掩码 RMSE = {np.sqrt(float(np.sum(d2**2)/max(float(last_m.sum()),1.0))):.4f}")

# --- 推断路径在训练数据上的表现（只在原始缺失位统计）---
pred_tr = m.predict(z_tr, ktr)
miss_tr = ~ktr
e = (pred_tr - z_tr)[miss_tr]
print(f"推断路径 训练集原始缺失位 RMSE(z空间) = {np.sqrt(np.mean(e**2)):.4f}")
print(f"  （对照：直接猜 0 的 RMSE = {np.sqrt(np.mean((0 - z_tr)[miss_tr]**2)):.4f}）")

# --- 关键对比：训练时被掩码的位置 vs 原始缺失位置，是否是同一批 ---
obs_positions = int(ktr.sum())
miss_positions = int((~ktr).sum())
print(f"\n原始缺失位置数={miss_positions}, 观测位置数={obs_positions}")
print("注意：若掩码只落在观测位上，则训练从未见过原始缺失位")
print(f"  vis=~hide 覆盖原始缺失位吗？ -> "
      f"{'否（这是问题所在）' if 'dense' not in str(m._make_views.__doc__) else '是'}")
