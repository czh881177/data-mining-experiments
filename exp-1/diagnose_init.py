"""定位新版效果差的原因：测试零初始化/跳连的影响。"""
import sys, time
sys.path.insert(0, ".")
import numpy as np
from src import missing, systems, metrics
from src.fprm import FPRM
from src.utils import Standardizer

traj, _ = systems.generate_system("lorenz96", n_steps=4000+1000+500, seed=7, n_transient=3000)
traj = traj[500:]
train, test = traj[:4000], traj[4000:5000]
mech, rate = "block", 0.5
ktr = missing.make_missing(train, mech, rate, seed=100)
kte = missing.make_missing(test, mech, rate, seed=5100)
xo_tr = missing.apply_missing(train, ktr)
xo_te = missing.apply_missing(test, kte)
std = Standardizer().fit(xo_tr, ktr)
z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))
z_te = std.transform(np.nan_to_num(xo_te, nan=0.0))

configs = [
    ("default (zero_init+skip)", dict()),
    ("no_zero_init", dict(_zero_last=False)),
    ("no_skip", dict(skip_gain=0.0)),
    ("no_zero+no_skip", dict(_zero_last=False, skip_gain=0.0)),
]
for tag, extra in configs:
    m = FPRM(window=24, latent=64, hidden=256, epochs=80, batch=512,
             lr=3e-3, seed=0, n_modes=8, n_view_train=4, n_view_pred=8)
    # 手动覆盖内部初始化
    if "_zero_last" in extra:
        m._zero_last_override = extra["_zero_last"]
    if "skip_gain" in extra:
        m.skip_gain = extra["skip_gain"]
    t0 = time.perf_counter()
    m.fit(z_tr, ktr, n_round=1)
    t1 = time.perf_counter()
    pred = std.inverse(m.predict(z_te, kte))
    ev = metrics.evaluate(test, pred, kte)
    print(f"{tag:25s}: M_RMSE={ev['M_RMSE']:.4f} M_Corr={ev['M_Corr']:.4f} train={t1-t0:.0f}s")
