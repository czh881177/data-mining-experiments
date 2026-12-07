"""快速验证 DFC 单尺度输入下是否收敛。"""
import sys, time
import numpy as np
sys.path.insert(0, ".")
from src import missing, systems, metrics
from src.fprm import FPRM, DFCFPRM
from src.utils import Standardizer

traj, _ = systems.generate_system("lorenz96", n_steps=3800, seed=7)
train, test = traj[:3000], traj[3000:3800]
ktr = missing.make_missing(train, "point", 0.5, seed=100)
kte = missing.make_missing(test, "point", 0.5, seed=5100)
xo_tr = missing.apply_missing(train, ktr)
xo_te = missing.apply_missing(test, kte)
std = Standardizer().fit(xo_tr, ktr)
z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))
z_te = std.transform(np.nan_to_num(xo_te, nan=0.0))

for cls, over in [(FPRM, {}),
                  (DFCFPRM, dict(lam_spec=0.2, lam_smooth=0.02, scales=(24,)))]:
    m = cls(window=24, latent=64, hidden=256, epochs=80, batch=512, lr=3e-3,
            seed=0, n_modes=8, n_view_train=2, n_view_pred=4, **over)
    t0 = time.perf_counter(); m.fit(z_tr, ktr); t1 = time.perf_counter()
    pred = std.inverse(m.predict(z_te, kte))
    ev = metrics.evaluate(test, pred, kte)
    print(f"{m.name:22s} M_RMSE={ev['M_RMSE']:.4f} M_Corr={ev['M_Corr']:.4f} "
          f"RMSE={ev['RMSE']:.4f} train={t1-t0:.0f}s params={m.n_params:,}")
