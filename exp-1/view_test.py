"""验证"掩码模式记忆"假设：增加自监督视图数是否显著改善泛化。

若假设成立，则视图数越多、训练/测试的泛化差距越小，缺失位误差显著下降。
"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, ".")

from src import metrics, missing, systems  # noqa: E402
from src.fprm import FPRM  # noqa: E402
from src.utils import Standardizer  # noqa: E402

rate = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 120
traj, _ = systems.generate_system("lorenz96", n_steps=1800 + 800 + 500, seed=7)
traj = traj[500:]
train, test = traj[:1800], traj[1800:2600]
ktr = missing.make_missing(train, "point", rate, seed=100)
kte = missing.make_missing(test, "point", rate, seed=5100)
xo_tr = missing.apply_missing(train, ktr)
xo_te = missing.apply_missing(test, kte)
std = Standardizer().fit(xo_tr, ktr)
z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))
z_te = std.transform(np.nan_to_num(xo_te, nan=0.0))

for nv in (2, 4, 8, 16):
    m = FPRM(window=24, latent=64, hidden=256, epochs=epochs, batch=256,
             lr=3e-3, seed=0, n_view_train=nv, n_view_pred=8)
    t0 = time.time()
    m.fit(z_tr, ktr)
    t1 = time.time()
    p = std.inverse(m.predict(z_te, kte))
    ev = metrics.evaluate(test, p, kte)
    # 训练集上的表现（同分布自监督掩码）
    ptr = std.inverse(m.predict(z_tr, ktr))
    ev_tr = metrics.evaluate(train, ptr, ktr)
    print(f"  视图数={nv:2d}  训练损失={m.history[-1]['loss_rec']:.5f}  "
          f"训练集M_RMSE={ev_tr['M_RMSE']:.4f}  测试集M_RMSE={ev['M_RMSE']:.4f}  "
          f"测试M_Corr={ev['M_Corr']:.4f}  ({t1 - t0:.0f}s)")

from src import baselines  # noqa: E402
lin, _ = baselines.run_baseline("linear", xo_te)
print(f"  线性插值 测试集M_RMSE={metrics.evaluate(test, lin, kte)['M_RMSE']:.4f}")
