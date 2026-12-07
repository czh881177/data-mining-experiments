"""用 numpy+Pillow 绘图器从 results/main_full.csv 生成对比图表。"""
from __future__ import annotations
import csv, os, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.figures import Figure, short_name  # noqa: E402

RESULT_DIR = "results"
FIG_DIR = "figures"

METHOD_ORDER = ["zero", "mean", "linear", "knn", "itersvd", "ridge_delay", "FPRM", "DFCFPRM"]
METHOD_COLORS = {
    "zero": "#9e9e9e", "mean": "#c5b0d5", "linear": "#2ca02c",
    "knn": "#9467bd", "itersvd": "#8c564b", "ridge_delay": "#17becf",
    "FPRM": "#1f77b4", "DFCFPRM": "#d62728",
}
EMPHASIS = {"FPRM", "DFCFPRM"}
MECH_TITLES = {"point": "随机点缺失", "block": "连续块缺失", "dim": "整维缺失"}


def load_rows():
    rows = []
    with open(os.path.join(RESULT_DIR, "main_full.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for k in ("rate", "RMSE", "NRMSE", "Corr", "M_RMSE", "M_NRMSE",
                      "M_Corr", "train_time", "predict_time"):
                if k in r and r[k] not in ("", "nan"):
                    try:
                        r[k] = float(r[k])
                    except ValueError:
                        r[k] = np.nan
                else:
                    r[k] = np.nan
            rows.append(r)
    return rows


def grouped(rows, mech, metric):
    out = defaultdict(lambda: ([], []))
    for r in rows:
        if r.get("mech") != mech:
            continue
        v = r.get(metric, np.nan)
        if not np.isfinite(v):
            continue
        out[r["method"]][0].append(r["rate"] * 100.0)
        out[r["method"]][1].append(v)
    res = {}
    for m, (xs, ys) in out.items():
        o = np.argsort(xs)
        res[m] = (np.array(xs)[o], np.array(ys)[o])
    return res


def panel_metric(rows, metric, fname, ylabel, logy=True, ylim=None):
    fig = Figure(width=1600, height=560, margin=(90, 30, 60, 90))
    for i, mech in enumerate(("point", "block", "dim")):
        l = i * 0.333 + 0.01
        r = (i + 1) * 0.333 - 0.01
        ax = fig.add_axes((l, 0.08, r, 0.88))
        g = grouped(rows, mech, metric)
        for m in METHOD_ORDER:
            if m not in g:
                continue
            xs, ys = g[m]
            ax.plot(xs, ys, label=short_name(m), color=METHOD_COLORS[m],
                    marker="o" if m in EMPHASIS else None)
        ax.set(title=MECH_TITLES[mech], xlabel="缺失比例(%)" if i == 1 else "",
               ylabel=ylabel if i == 0 else "", logy=logy,
               xticks=[10, 30, 50, 70])
        if ylim:
            ax.set(ylim=ylim)
        if i == 2:
            ax.set(legend=True)
        else:
            ax.set(legend=False)
    fig.save(os.path.join(FIG_DIR, fname))
    print("saved", fname)


def fig_runtime(rows, fname):
    agg = defaultdict(lambda: [0.0, 0])
    for r in rows:
        t = r.get("train_time", 0.0) + r.get("predict_time", 0.0)
        agg[r["method"]][0] += t
        agg[r["method"]][1] += 1
    names = [m for m in METHOD_ORDER if m in agg]
    means = np.array([agg[n][0] / max(agg[n][1], 1) for n in names])
    fig = Figure(width=1000, height=560, margin=(160, 60, 60, 80))
    ax = fig.add_axes((0.02, 0.08, 0.98, 0.88))
    ypos = np.arange(len(names))
    for i, (n, v) in enumerate(zip(names, means)):
        ax.bar([i], [v], label=short_name(n), color=METHOD_COLORS[n], width=0.7)
    ax.set(title="各方法平均运行时间对比", xlabel="",
           ylabel="平均耗时 (秒)", logy=True,
           xticks=ypos, xticklabels=[short_name(n) for n in names],
           legend=False)
    fig.save(os.path.join(FIG_DIR, fname))
    print("saved", fname)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    rows = load_rows()
    print(f"loaded {len(rows)} rows")
    panel_metric(rows, "M_RMSE", "fig1_mrmse_vs_rate.png",
                 "M-RMSE (仅缺失位, 对数轴)", logy=True)
    panel_metric(rows, "RMSE", "fig2_rmse_vs_rate.png",
                 "RMSE (全序列, 对数轴)", logy=True)
    panel_metric(rows, "M_Corr", "fig3_corr_vs_rate.png",
                 "M-Corr (缺失位相关系数)", logy=False, ylim=(-0.2, 1.05))
    fig_runtime(rows, "fig4_runtime.png")


if __name__ == "__main__":
    main()
