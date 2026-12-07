"""二分定位 DFC-FPRM 哪个损失项有害。"""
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

configs = [
    ("FPRM", FPRM, {}),
    ("DFC spec=0.1", DFCFPRM, dict(lam_spec=0.1, lam_smooth=0.0, scales=(24,))),
    ("DFC smooth=0.05", DFCFPRM, dict(lam_spec=0.0, lam_smooth=0.05, scales=(24,))),
    ("DFC spec=0.05", DFCFPRM, dict(lam_spec=0.05, lam_smooth=0.0, scales=(24,))),
]
for name, cls, over in configs:
    m = cls(window=24, latent=64, hidden=256, epochs=80, batch=512, lr=3e-3,
            seed=0, n_modes=8, n_view_train=2, n_view_pred=4, **over)
    m.fit(z_tr, ktr)
    pred = std.inverse(m.predict(z_te, kte))
    ev = metrics.evaluate(test, pred, kte)
    print(f"{name:20s} M_RMSE={ev['M_RMSE']:.4f} M_Corr={ev['M_Corr']:.4f} "
          f"RMSE={ev['RMSE']:.4f}")
