"""主实验：在不同合成动力系统 / 缺失机制 / 缺失比例下对比全部方法。

设计
----
* 数据：训练段与测试段不重叠；测试段同样人工制造缺失，用于评价"恢复"能力。
* 基线：零填充、均值填充、线性插值、时间 k-NN、迭代 SVD、延迟嵌入岭回归。
* 神经方法：FPRM（原文方法复现）与 DFC-FPRM（本文改进）。
  两者网络结构与训练设置完全相同，仅损失项与输入表示不同，构成严格消融。
* 指标：RMSE / NRMSE / Corr（全序列），M_RMSE / M_NRMSE / M_Corr（仅缺失位）。
* 记录训练时间、推断时间与参数量。

输出：results/<tag>.csv 与 results/<tag>_meta.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import baselines, metrics, missing, systems  # noqa: E402
from src.fprm import DFCFPRM, FPRM  # noqa: E402
from src.utils import Standardizer  # noqa: E402

RESULT_DIR = "results"


def build_data(syskey: str, t_train: int, t_test: int, seed: int = 7,
               burn: int = 500):
    traj, spec = systems.generate_system(syskey, n_steps=t_train + t_test + burn,
                                         seed=seed, n_transient=3000)
    traj = traj[burn:burn + t_train + t_test]
    return traj[:t_train], traj[t_train:], spec


def nn_kwargs(a, cls):
    kw = dict(window=a.window, latent=a.latent, hidden=a.hidden,
              epochs=a.epochs, batch=a.batch, lr=a.lr, seed=0,
              n_modes=a.n_modes, n_view_train=a.n_view_train,
              n_view_pred=a.n_view_pred)
    if cls is DFCFPRM:
        kw.update(lam_spec=a.lam_spec, lam_smooth=a.lam_smooth,
                  scales=tuple(int(s) for s in a.scales.split(",")))
    return kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="lorenz96")
    ap.add_argument("--mechs", default="point,block,dim")
    ap.add_argument("--rates", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--t-train", type=int, default=4000)
    ap.add_argument("--t-test", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--latent", type=int, default=64)
    ap.add_argument("--window", type=int, default=24)
    ap.add_argument("--n-modes", type=int, default=8)
    ap.add_argument("--n-view-train", type=int, default=4)
    ap.add_argument("--n-view-pred", type=int, default=8)
    ap.add_argument("--lam-spec", type=float, default=0.4)
    ap.add_argument("--lam-smooth", type=float, default=0.05)
    ap.add_argument("--scales", default="8,16,24")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--baselines-only", action="store_true")
    ap.add_argument("--nn-only", action="store_true")
    args = ap.parse_args()

    os.makedirs(RESULT_DIR, exist_ok=True)
    syskeys = args.systems.split(",")
    mechs = args.mechs.split(",")
    rates = [float(r) for r in args.rates.split(",")]

    rows: list[dict] = []
    t_start = time.perf_counter()
    for syskey in syskeys:
        train, test, spec = build_data(syskey, args.t_train, args.t_test)
        print(f"\n### 系统 {syskey} (dim={spec.dim}) train={train.shape} "
              f"test={test.shape}")
        for mech in mechs:
            for rate in rates:
                ktr = missing.make_missing(train, mech, rate, seed=100)
                kte = missing.make_missing(test, mech, rate, seed=5100)
                xo_tr = missing.apply_missing(train, ktr)
                xo_te = missing.apply_missing(test, kte)
                base = dict(system=syskey, dim=spec.dim, mech=mech, rate=rate,
                            obs_ratio=float(ktr.mean()))
                print(f"  {syskey} {mech} rate={rate}: 观测率={ktr.mean():.3f}")
                if not args.nn_only:
                    for bname in ("zero", "mean", "linear", "knn",
                                  "itersvd", "ridge_delay"):
                        est, el = baselines.run_baseline(bname, xo_te)
                        m = metrics.evaluate(test, est, kte)
                        rows.append({**base, **m, "method": bname,
                                     "label": baselines.BASELINE_LABELS[bname],
                                     "train_time": 0.0, "predict_time": el,
                                     "n_params": 0})
                if args.baselines_only:
                    continue
                std = Standardizer().fit(xo_tr, ktr)
                z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))
                z_te = std.transform(np.nan_to_num(xo_te, nan=0.0))
                for cls in (FPRM, DFCFPRM):
                    model = cls(**nn_kwargs(args, cls))
                    t0 = time.perf_counter()
                    model.fit(z_tr, ktr)
                    t1 = time.perf_counter()
                    pred = std.inverse(model.predict(z_te, kte))
                    t2 = time.perf_counter()
                    m = metrics.evaluate(test, pred, kte)
                    rows.append({**base, **m, "method": cls.__name__,
                                 "label": cls.name,
                                 "train_time": t1 - t0,
                                 "predict_time": t2 - t1,
                                 "n_params": model.n_params,
                                 "self_mask": model._self_mask_value})
                    print(f"    {cls.name:18s} RMSE={m['RMSE']:.4f} "
                          f"M_RMSE={m['M_RMSE']:.4f} M_Corr={m['M_Corr']:.4f} "
                          f"train={t1 - t0:.1f}s")
                # 每个配置后落盘，避免长任务丢失结果
                _save(rows, args.tag)
        # 中途落盘，避免长任务丢失结果
        _save(rows, args.tag)
    _save(rows, args.tag)
    print(f"\n总耗时 {(time.perf_counter() - t_start) / 60:.1f} 分钟，"
          f"{len(rows)} 行 -> {RESULT_DIR}/{args.tag}.csv")


FIELDS = ["system", "dim", "mech", "rate", "obs_ratio", "method", "label",
          "RMSE", "NRMSE", "Corr", "M_RMSE", "M_NRMSE", "M_Corr",
          "train_time", "predict_time", "n_params", "self_mask"]


def _save(rows, tag):
    if not rows:
        return
    path = os.path.join(RESULT_DIR, f"{tag}.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
