"""快速冒烟测试：验证数据生成、缺失机制、基线与 FPRM 训练是否可用，并测速。"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, ".")

from src import baselines, metrics, missing, systems  # noqa: E402
from src.fprm import DFCFPRM, FPRM  # noqa: E402
from src.utils import Standardizer  # noqa: E402

T_TRAIN = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
RATE = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5

print("=" * 70)
print("1) 合成动力系统")
for key in ("lorenz63", "lorenz96", "rossler21"):
    traj, spec = systems.generate_system(key, n_steps=600, seed=1)
    print(f"  {key:12s} dim={spec.dim:3d} shape={traj.shape} "
          f"|x|max={np.abs(traj).max():8.3f} std={traj.std():.4f}")

traj, spec = systems.generate_system("lorenz96", n_steps=T_TRAIN + 800, seed=7)
train = traj[:T_TRAIN]
test = traj[T_TRAIN:]
keep_tr = missing.make_missing(train, "point", RATE, seed=11)
keep_te = missing.make_missing(test, "point", RATE, seed=12)
print(f"\n训练段 {train.shape} 观测率={keep_tr.mean():.3f}")

print("\n2) 基线")
x_obs_tr = missing.apply_missing(train, keep_tr)
x_obs_te = missing.apply_missing(test, keep_te)
for name in ("zero", "mean", "linear", "knn", "itersvd", "ridge_delay"):
    est, el = baselines.run_baseline(name, x_obs_te)
    m = metrics.evaluate(test, est, keep_te)
    print(f"  {name:12s} RMSE={m['RMSE']:.4f} NRMSE={m['NRMSE']:.4f} "
          f"Corr={m['Corr']:.4f} M_RMSE={m['M_RMSE']:.4f} t={el:.2f}s")

print("\n3) 标准化（仅用观测统计）")
std = Standardizer().fit(x_obs_tr, keep_tr)
z_tr = std.transform(np.nan_to_num(x_obs_tr, nan=0.0))
z_te = std.transform(np.nan_to_num(x_obs_te, nan=0.0))

print(f"\n4) FPRM 训练 (T_train={T_TRAIN}, epochs={EPOCHS}, rate={RATE})")
for cls, kw, tag in (
    (FPRM, {}, "FPRM"),
    (DFCFPRM, {}, "DFC-FPRM"),
):
    model = cls(epochs=EPOCHS, batch=512, window=24, latent=48, hidden=256,
                seed=0, verbose=True, **kw)
    t0 = time.perf_counter()
    model.fit(z_tr, keep_tr)
    t1 = time.perf_counter()
    pred_z = model.predict(z_te, keep_te)
    pred = std.inverse(pred_z)
    m = metrics.evaluate(test, pred, keep_te)
    print(f"  {tag:10s} train={t1 - t0:6.2f}s predict={time.perf_counter() - t1:5.2f}s "
          f"params={model.n_params:,}")
    print(f"    RMSE={m['RMSE']:.4f} NRMSE={m['NRMSE']:.4f} Corr={m['Corr']:.4f} "
          f"M_RMSE={m['M_RMSE']:.4f} M_Corr={m['M_Corr']:.4f}")
print("\n冒烟测试完成。")
