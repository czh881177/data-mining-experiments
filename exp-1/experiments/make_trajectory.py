"""生成典型恢复轨迹可视化：真值 vs 观测 vs 各方法恢复（单段放大）。"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import baselines, metrics, missing, systems  # noqa: E402
from src.fprm import DFCFPRM, FPRM  # noqa: E402
from src.figures import Figure  # noqa: E402
from src.utils import Standardizer  # noqa: E402

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "figures", "fig5_trajectory.png")


def main():
    traj, _ = systems.generate_system("lorenz96", n_steps=3800, seed=7)
    train, test = traj[:3000], traj[3000:3800]
    mech, rate = "block", 0.5
    ktr = missing.make_missing(train, mech, rate, seed=100)
    kte = missing.make_missing(test, mech, rate, seed=5100)
    xo_tr = missing.apply_missing(train, ktr)
    xo_te = missing.apply_missing(test, kte)

    lin, _ = baselines.run_baseline("linear", xo_te)

    std = Standardizer().fit(xo_tr, ktr)
    z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))
    z_te = std.transform(np.nan_to_num(xo_te, nan=0.0))
    preds = {}
    for cls in (FPRM, DFCFPRM):
        kw = dict(window=24, latent=64, hidden=256, epochs=80, batch=512,
                  lr=3e-3, seed=0, n_modes=8, n_view_train=2, n_view_pred=4)
        if cls is DFCFPRM:
            kw.update(lam_spec=0.05, lam_smooth=0.005, scales=(24,))
        m = cls(**kw)
        m.fit(z_tr, ktr)
        preds[cls.name] = std.inverse(m.predict(z_te, kte))

    # 选一段可视化
    t0, t1 = 200, 400
    ch = 0
    true = test[t0:t1, ch]
    obs = test[t0:t1, ch].copy()
    obs[~kte[t0:t1, ch]] = np.nan

    fig = Figure(width=1300, height=520, title_size=19, label_size=16,
                tick_size=13, margin=(70, 40, 70, 60))
    ax = fig.add_axes((0.03, 0.04, 0.98, 0.95))
    tt = np.arange(t0, t1)
    ax.plot(tt, true, label="真值", color="#222222", style="-")
    ax.plot(tt, lin[t0:t1, ch], label="线性插值", color="#d62728")
    ax.plot(tt, preds["FPRM (原文方法)"][t0:t1, ch], label="FPRM", color="#1f77b4")
    ax.plot(tt, preds["DFC-FPRM (本文改进)"][t0:t1, ch],
            label="DFC-FPRM", color="#2ca02c")
    # 观测点
    ax.plot(tt, obs, label="观测点", color="#888888", marker="o", style="o")
    ax.set(title=f"Lorenz96 通道{ch} 块缺失(50%)恢复曲线",
           xlabel="时间步", ylabel="状态值")
    fig.save(FIG)
    print("saved", FIG)


if __name__ == "__main__":
    main()
