"""训练收敛探针：检查 FPRM 能否把训练损失压到接近 0（即是否"能拟合"）。"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, ".")

from src import missing, systems  # noqa: E402
from src.fprm import FPRM  # noqa: E402
from src.utils import Standardizer  # noqa: E402

rate = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 400
ttrain = int(sys.argv[3]) if len(sys.argv) > 3 else 1500

traj, _ = systems.generate_system("lorenz96", n_steps=ttrain + 800 + 500, seed=7)
traj = traj[500:]
train, test = traj[:ttrain], traj[ttrain:ttrain + 800]
ktr = missing.make_missing(train, "point", rate, seed=100)
kte = missing.make_missing(test, "point", rate, seed=5100)
xo_tr = missing.apply_missing(train, ktr)
xo_te = missing.apply_missing(test, kte)
std = Standardizer().fit(xo_tr, ktr)
z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))
z_te = std.transform(np.nan_to_num(xo_te, nan=0.0))

m = FPRM(window=24, latent=64, hidden=256, epochs=epochs, batch=256,
         lr=3e-3, seed=0)
m.fit(z_tr, ktr)
h = m.history
for i in (0, epochs // 10, epochs // 4, epochs // 2, epochs - 1):
    print(f"  epoch {i:4d}: loss_rec={h[i]['loss_rec']:.5f}")
pred = std.inverse(m.predict(z_te, kte))
from src import metrics  # noqa: E402
ev = metrics.evaluate(test, pred, kte)
print(f"  测试: RMSE={ev['RMSE']:.4f} M_RMSE={ev['M_RMSE']:.4f} "
      f"M_Corr={ev['M_Corr']:.4f}")
from src import baselines  # noqa: E402
lin, _ = baselines.run_baseline("linear", xo_te)
el = metrics.evaluate(test, lin, kte)
print(f"  线性: RMSE={el['RMSE']:.4f} M_RMSE={el['M_RMSE']:.4f}")
