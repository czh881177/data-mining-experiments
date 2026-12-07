"""快速验证新版迭代自精化 FPRM 的效果。"""
import sys, time
sys.path.insert(0, ".")
import numpy as np
from src import missing, systems, metrics, baselines
from src.fprm import FPRM, DFCFPRM
from src.utils import Standardizer

traj, _ = systems.generate_system("lorenz96", n_steps=3800, seed=7)
train, test = traj[:3000], traj[3000:3800]
for mech, rate in [("point", 0.5), ("block", 0.5)]:
    ktr = missing.make_missing(train, mech, rate, seed=100)
    kte = missing.make_missing(test, mech, rate, seed=5100)
    xo_tr = missing.apply_missing(train, ktr)
    xo_te = missing.apply_missing(test, kte)
    lin, _ = baselines.run_baseline("linear", xo_te)
    el = metrics.evaluate(test, lin, kte)
    std = Standardizer().fit(xo_tr, ktr)
    z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))
    z_te = std.transform(np.nan_to_num(xo_te, nan=0.0))
    print(f"=== {mech} rate={rate} ===")
    print(f"  线性插值: M_RMSE={el['M_RMSE']:.4f} M_Corr={el['M_Corr']:.4f}")
    for cls, kw, tag in [
        (FPRM, {}, "FPRM"),
        (DFCFPRM, dict(lam_spec=0.05, lam_smooth=0.0, scales=(24,)), "DFC"),
    ]:
        m = cls(window=24, latent=64, hidden=256, epochs=60, batch=512,
                lr=3e-3, seed=0, n_modes=8, n_view_train=4, n_view_pred=8, **kw)
        t0 = time.perf_counter()
        m.fit(z_tr, ktr)
        t1 = time.perf_counter()
        pred = std.inverse(m.predict(z_te, kte))
        ev = metrics.evaluate(test, pred, kte)
        print(f"  {tag:5s}: M_RMSE={ev['M_RMSE']:.4f} M_Corr={ev['M_Corr']:.4f} "
              f"train={t1-t0:.0f}s n_round={m.n_round}")
