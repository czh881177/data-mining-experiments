"""快速验证 n_round=1 vs 3 对修复后模型的影响。"""
import sys, time
sys.path.insert(0, ".")
import numpy as np
from src import missing, systems, metrics, baselines
from src.fprm import FPRM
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
    print(f"=== {mech} rate={rate}  linear M_RMSE={el['M_RMSE']:.4f} ===")
    for nr in [1, 3]:
        m = FPRM(window=24, latent=64, hidden=256, epochs=80, batch=512,
                 lr=3e-3, seed=0, n_modes=8, n_view_train=4, n_view_pred=8)
        t0 = time.perf_counter()
        m.fit(z_tr, ktr, n_round=nr)
        t1 = time.perf_counter()
        pred = std.inverse(m.predict(z_te, kte))
        ev = metrics.evaluate(test, pred, kte)
        print(f"  n_round={nr}: M_RMSE={ev['M_RMSE']:.4f} M_Corr={ev['M_Corr']:.4f} ({t1-t0:.0f}s)")
