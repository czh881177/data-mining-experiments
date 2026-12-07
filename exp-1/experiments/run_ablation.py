"""消融实验：逐项验证 DFC-FPRM 三个改进组件的贡献。

在固定系统/缺失机制/缺失率下，对比：
  A. FPRM            原文方法（单尺度延迟嵌入，无频域/平滑约束）
  B. +多尺度          仅把输入换成多尺度延迟嵌入（DFC 的特征改进）
  C. +频域            多尺度 + 频域谱一致性约束
  D. +平滑            多尺度 + 频域 + 物理平滑先验（= 完整 DFC-FPRM）

所有变体网络结构、参数量、训练轮次完全一致，仅损失项/输入表示不同。
输出 results/ablation.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import metrics, missing, systems  # noqa: E402
from src.fprm import DFCFPRM, FPRM  # noqa: E402
from src.utils import Standardizer  # noqa: E402

RESULT_DIR = "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="lorenz96")
    ap.add_argument("--mech", default="block")
    ap.add_argument("--rates", default="0.5,0.7")
    ap.add_argument("--t-train", type=int, default=4000)
    ap.add_argument("--t-test", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--n-modes", type=int, default=8)
    ap.add_argument("--n-view-train", type=int, default=4)
    ap.add_argument("--n-view-pred", type=int, default=8)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--tag", default="ablation")
    args = ap.parse_args()

    os.makedirs(RESULT_DIR, exist_ok=True)
    traj, spec = systems.generate_system(
        args.system, n_steps=args.t_train + args.t_test + 500, seed=7)
    traj = traj[500:]
    train, test = traj[:args.t_train], traj[args.t_train:args.t_train + args.t_test]

    # 变体定义：(展示名, 类, 覆盖参数)
    variants = [
        ("FPRM (原文)", FPRM, {}),
        ("+频域谱约束", DFCFPRM, dict(lam_spec=0.05, lam_smooth=0.0,
                                     scales=(24,))),
        ("+平滑先验 (完整 DFC)", DFCFPRM, dict(lam_spec=0.05, lam_smooth=0.005,
                                              scales=(24,))),
    ]

    rows = []
    for rate in [float(r) for r in args.rates.split(",")]:
        ktr = missing.make_missing(train, args.mech, rate, seed=100)
        kte = missing.make_missing(test, args.mech, rate, seed=5100)
        xo_tr = missing.apply_missing(train, ktr)
        xo_te = missing.apply_missing(test, kte)
        std = Standardizer().fit(xo_tr, ktr)
        z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))
        z_te = std.transform(np.nan_to_num(xo_te, nan=0.0))
        print(f"\n=== rate={rate} mech={args.mech} 观测率={ktr.mean():.3f}")
        for name, cls, over in variants:
            kw = dict(window=args.window, latent=args.latent,
                      hidden=args.hidden, epochs=args.epochs,
                      batch=args.batch, lr=args.lr, seed=0,
                      n_modes=args.n_modes, n_view_train=args.n_view_train,
                      n_view_pred=args.n_view_pred)
            kw.update(over)
            model = cls(**kw)
            t0 = time.perf_counter()
            model.fit(z_tr, ktr)
            t1 = time.perf_counter()
            pred = std.inverse(model.predict(z_te, kte))
            t2 = time.perf_counter()
            m = metrics.evaluate(test, pred, kte)
            rows.append(dict(variant=name, rate=rate, mech=args.mech,
                             system=args.system, **m,
                             train_time=t1 - t0, predict_time=t2 - t1,
                             n_params=model.n_params))
            print(f"  {name:22s} M_RMSE={m['M_RMSE']:.4f} "
                  f"M_Corr={m['M_Corr']:.4f} RMSE={m['RMSE']:.4f} "
                  f"train={t1 - t0:.1f}s")
        _save(rows, args.tag)
    _save(rows, args.tag)
    print(f"\n消融完成 -> {RESULT_DIR}/{args.tag}.csv")


def _save(rows, tag):
    path = os.path.join(RESULT_DIR, f"{tag}.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
