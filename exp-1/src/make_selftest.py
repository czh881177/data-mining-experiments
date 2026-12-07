"""重新生成 figures/_selftest.png：绘图模块自测图（matplotlib 版）。

左：point 缺失下 RMSE 随缺失比例变化（折线）
右：block@rate=0.7 时各方法 NRMSE 对比（柱状）
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc",
           r"C:\Windows\Fonts\simhei.ttf"):
    if os.path.exists(_p):
        try:
            font_manager.fontManager.addfont(_p)
        except Exception:
            pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.9})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "_selftest.png")

STYLE = {
    "linear":      ("Linear",  "#2ca02c", "-"),
    "knn":         ("kNN",     "#d62728", "-"),
    "itersvd":     ("IterSVD","#8c564b", "--"),
    "FPRM":        ("FPRM",   "#ff7f0e", "-"),
    "DFCFPRM":     ("DFC-FPRM","#9467bd", "-"),
}
DISPLAY = {"zero": "Zero", "mean": "Mean", "linear": "Linear", "knn": "kNN",
           "itersvd": "IterSVD", "ridge_delay": "Ridge-Delay",
           "FPRM": "FPRM", "DFCFPRM": "DFC-FPRM"}


def load():
    rows = []
    for fn in ("main.csv", "block.csv"):
        with open(os.path.join(ROOT, "results", fn), encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                for k in ("rate", "RMSE", "NRMSE"):
                    r[k] = float(r[k]) if r.get(k) not in ("", None) else np.nan
                rows.append(r)
    return rows


def main():
    rows = load()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.14, wspace=0.25)

    # 左：point 缺失 RMSE vs rate
    by = defaultdict(lambda: ([], []))
    for r in rows:
        if r["mech"] != "point" or r["method"] not in STYLE:
            continue
        by[r["method"]][0].append(r["rate"] * 100)
        by[r["method"]][1].append(r["RMSE"])
    for m, (lab, c, ls) in STYLE.items():
        if m not in by:
            continue
        xs, ys = by[m]
        o = np.argsort(xs)
        ax1.plot(np.array(xs)[o], np.array(ys)[o], label=lab, color=c, ls=ls,
                 lw=2.0, marker="o", ms=5.5)
    ax1.set_title("缺失率—RMSE 对比 (Lorenz96, point)", fontweight="bold")
    ax1.set_xlabel("缺失比例 (%)")
    ax1.set_ylabel("RMSE")
    ax1.set_xticks([10, 30, 50])
    ax1.legend(frameon=False, fontsize=9.5)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)

    # 右：block rate=0.7 各方法 NRMSE 柱状
    names, vals = [], []
    for r in rows:
        if r["mech"] == "block" and abs(r["rate"] - 0.7) < 1e-9:
            names.append(DISPLAY.get(r["method"], r["method"]))
            vals.append(r["NRMSE"])
    order = np.argsort(vals)
    names = [names[i] for i in order]
    vals = [vals[i] for i in order]
    ax2.bar(range(len(names)), vals, color="#4c78a8", edgecolor="white", zorder=3)
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=30, ha="right")
    ax2.set_title("block 缺失 rate=70% 各方法 NRMSE", fontweight="bold")
    ax2.set_ylabel("NRMSE")
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    print("saved", OUT)


if __name__ == "__main__":
    main()
