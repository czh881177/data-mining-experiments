"""调参脚本：观察不同缺失率下基线与 FPRM/DFC-FPRM 的表现，确定训练轮数等超参。"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, ".")

from src import baselines, metrics, missing, systems  # noqa: E402
from src.fprm import DFCFPRM, FPRM  # noqa: E402
from src.utils import Standardizer  # noqa: E402

T_TRAIN = 4000
T_TEST = 1200
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
SYSKEY = sys.argv[2] if len(sys.argv) > 2 else "lorenz96"

traj, spec = systems.generate_system(SYSKEY, n_steps=T_TRAIN + T_TEST + 200, seed=7)
traj = traj[200:]
train, test = traj[:T_TRAIN], traj[T_TRAIN:T_TRAIN + T_TEST]
print(f"系统 {SYSKEY} dim={spec.dim}  train={train.shape} test={test.shape}")

for rate in (0.3, 0.5, 0.7, 0.9):
    for mech in ("point", "block"):
        ktr = missing.make_missing(train, mech, rate, seed=100)
        kte = missing.make_missing(test, mech, rate, seed=200)
        xo_tr = missing.apply_missing(train, ktr)
        xo_te = missing.apply_missing(test, kte)
        print(f"\n=== rate={rate} mech={mech} 观测率={ktr.mean():.3f}")
        for name in ("linear", "knn", "ridge_delay", "itersvd"):
            est, el = baselines.run_baseline(name, xo_te)
            m = metrics.evaluate(test, est, kte)
            print(f"  {name:12s} RMSE={m['RMSE']:.4f} NRMSE={m['NRMSE']:.4f} "
                  f"Corr={m['Corr']:.4f} M_RMSE={m['M_RMSE']:.4f} t={el:.2f}")
        std = Standardizer().fit(xo_tr, ktr)
        z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))
        z_te = std.transform(np.nan_to_num(xo_te, nan=0.0))
        for cls, tag in ((FPRM, "FPRM"), (DFCFPRM, "DFC-FPRM")):
            model = cls(epochs=EPOCHS, batch=512, window=24, latent=48,
                        hidden=256, lr=3e-3, seed=0, n_iter=2)
            t0 = time.perf_counter()
            model.fit(z_tr, ktr)
            t1 = time.perf_counter()
            pred = std.inverse(model.predict(z_te, kte))
            m = metrics.evaluate(test, pred, kte)
            print(f"  {tag:12s} RMSE={m['RMSE']:.4f} NRMSE={m['NRMSE']:.4f} "
                  f"Corr={m['Corr']:.4f} M_RMSE={m['M_RMSE']:.4f} "
                  f"train={t1 - t0:.1f}s")
