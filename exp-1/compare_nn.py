"""对比脚本：在指定系统/缺失机制/缺失率下比较基线、FPRM 与 DFC-FPRM。

两个神经方法使用**完全相同的网络结构与训练设置**，唯一差别是损失项
（DFC-FPRM 额外加入频域谱一致性、平滑先验，并使用多尺度延迟嵌入），
因此结果可直接作为消融对比。
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

sys.path.insert(0, ".")

from src import baselines, metrics, missing, systems  # noqa: E402
from src.fprm import DFCFPRM, FPRM  # noqa: E402
from src.utils import Standardizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sys", default="lorenz96")
ap.add_argument("--mech", default="block")
ap.add_argument("--rates", default="0.5,0.7,0.9")
ap.add_argument("--t-train", type=int, default=3000)
ap.add_argument("--t-test", type=int, default=800)
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--hidden", type=int, default=256)
ap.add_argument("--window", type=int, default=24)
ap.add_argument("--latent", type=int, default=64)
ap.add_argument("--n-modes", type=int, default=8)
ap.add_argument("--lam-spec", type=float, default=0.4)
ap.add_argument("--lam-smooth", type=float, default=0.05)
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--only-nn", action="store_true")
a = ap.parse_args()

traj, spec = systems.generate_system(a.sys, n_steps=a.t_train + a.t_test + 500,
                                     seed=7)
traj = traj[500:]
train, test = traj[:a.t_train], traj[a.t_train:a.t_train + a.t_test]
print(f"{a.sys} dim={spec.dim} train={train.shape} test={test.shape} "
      f"hidden={a.hidden} latent={a.latent} W={a.window} K={a.n_modes} "
      f"epochs={a.epochs}")

for rate in [float(r) for r in a.rates.split(",")]:
    ktr = missing.make_missing(train, a.mech, rate, seed=100)
    kte = missing.make_missing(test, a.mech, rate, seed=5100)
    xo_tr = missing.apply_missing(train, ktr)
    xo_te = missing.apply_missing(test, kte)
    print(f"\n=== mech={a.mech} rate={rate} 观测率={ktr.mean():.3f}")
    if not a.only_nn:
        for name in ("linear", "knn", "ridge_delay", "itersvd"):
            est, el = baselines.run_baseline(name, xo_te)
            m = metrics.evaluate(test, est, kte)
            print(f"  {baselines.BASELINE_LABELS[name]:14s} "
                  f"RMSE={m['RMSE']:.4f} NRMSE={m['NRMSE']:.4f} "
                  f"Corr={m['Corr']:.4f} M_RMSE={m['M_RMSE']:.4f} t={el:.2f}s")
    std = Standardizer().fit(xo_tr, ktr)
    z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))
    z_te = std.transform(np.nan_to_num(xo_te, nan=0.0))
    res = {}
    for cls in (FPRM, DFCFPRM):
        kw = dict(window=a.window, latent=a.latent, hidden=a.hidden,
                  epochs=a.epochs, batch=a.batch, lr=a.lr, seed=0,
                  n_modes=a.n_modes)
        if cls is DFCFPRM:
            kw.update(lam_spec=a.lam_spec, lam_smooth=a.lam_smooth,
                      scales=(8, 16, a.window))
        mv = cls(**kw)
        t0 = time.perf_counter()
        mv.fit(z_tr, ktr)
        t1 = time.perf_counter()
        pred = std.inverse(mv.predict(z_te, kte))
        m = metrics.evaluate(test, pred, kte)
        res[cls.__name__] = m
        print(f"  {cls.name:18s} RMSE={m['RMSE']:.4f} NRMSE={m['NRMSE']:.4f} "
              f"Corr={m['Corr']:.4f} M_RMSE={m['M_RMSE']:.4f} "
              f"M_Corr={m['M_Corr']:.4f} train={t1 - t0:.1f}s "
              f"params={mv.n_params:,}")
    if len(res) == 2:
        f0, d0 = res["FPRM"]["M_RMSE"], res["DFCFPRM"]["M_RMSE"]
        imp = (f0 - d0) / f0 * 100
        print(f"  => DFC-FPRM 相对 FPRM 的 M_RMSE 改进: {imp:+.2f}%")
