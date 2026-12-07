"""诊断 FPRM 重构质量：检查预测值分布、与真值的相关性、以及"是否塌缩到均值"。"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, ".")

from src import baselines, metrics, missing, systems  # noqa: E402
from src.fprm import FPRM  # noqa: E402
from src.utils import Standardizer  # noqa: E402

rate = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
mech = sys.argv[2] if len(sys.argv) > 2 else "point"
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 80

traj, spec = systems.generate_system("lorenz96", n_steps=3000 + 800 + 500, seed=7)
traj = traj[500:]
train, test = traj[:3000], traj[3000:3800]
ktr = missing.make_missing(train, mech, rate, seed=100)
kte = missing.make_missing(test, mech, rate, seed=5100)

std = Standardizer().fit(missing.apply_missing(train, ktr), ktr)
z_tr = std.transform(np.nan_to_num(missing.apply_missing(train, ktr), nan=0.0))
z_te = std.transform(np.nan_to_num(missing.apply_missing(test, kte), nan=0.0))

import os
model = FPRM(window=24, latent=int(os.environ.get("LAT","48")), hidden=int(os.environ.get("HID","128")), epochs=epochs, batch=256, seed=0)
model.fit(z_tr, ktr)
zp = model.predict(z_te, kte)
pred = std.inverse(zp)

missing_mask = ~kte
tv = test[missing_mask]
pv = pred[missing_mask]
print(f"\nrate={rate} mech={mech} epochs={epochs}")
print(f"  真值(缺失位): mean={tv.mean():+.4f} std={tv.std():.4f} "
      f"min={tv.min():+.3f} max={tv.max():+.3f}")
print(f"  预测(缺失位): mean={pv.mean():+.4f} std={pv.std():.4f} "
      f"min={pv.min():+.3f} max={pv.max():+.3f}")
print(f"  相关系数 = {np.corrcoef(tv, pv)[0, 1]:.4f}")

m = metrics.evaluate(test, pred, kte)
lin, _ = baselines.run_baseline("linear", missing.apply_missing(test, kte))
ml = metrics.evaluate(test, lin, kte)
print(f"  FPRM  : RMSE={m['RMSE']:.4f} M_RMSE={m['M_RMSE']:.4f} "
      f"M_Corr={m['M_Corr']:.4f}")
print(f"  Linear: RMSE={ml['RMSE']:.4f} M_RMSE={ml['M_RMSE']:.4f} "
      f"M_Corr={ml['M_Corr']:.4f}")

# 预测是否塌缩到均值？比较预测方差与真值方差
print(f"\n  预测方差/真值方差 = {pv.var() / tv.var():.4f}  "
      f"（接近 0 表示塌缩到均值）")

# 只在缺失位做线性回归拟合 pred = a*true + b
A = np.vstack([tv, np.ones_like(tv)]).T
coef, *_ = np.linalg.lstsq(A, pv, rcond=None)
print(f"  最优仿射拟合 pred ≈ {coef[0]:.4f}*true + {coef[1]:+.4f}")

# 训练损失轨迹
h = model.history
print(f"\n  训练损失: 首={h[0]['loss_rec']:.4f} 末={h[-1]['loss_rec']:.4f} "
      f"最小={min(x['loss_rec'] for x in h):.4f}")
