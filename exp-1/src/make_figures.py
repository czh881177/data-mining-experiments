"""从 results/*.csv 生成论文式对比图表（matplotlib 版，清晰美观）。

输出到 figures/：
  fig1_mrmse_vs_rate.png   仅缺失位 M-RMSE 随缺失比例变化（point/block/dim 三分面）
  fig2_rmse_vs_rate.png    全序列 RMSE 随缺失比例变化
  fig3_corr_vs_rate.png    缺失位相关系数 M-Corr 随缺失比例变化
  fig4_runtime.png         各方法平均运行时间（训练+推断）横向柱状图

注意：results/ 下的 main.csv / block.csv / dim.csv 分别对应三种缺失机制，
三者全部读取并合并（旧版只读 main.csv，导致 block/dim 分面为空）。
"""
from __future__ import annotations

import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ---------------------------------------------------------------------------
# 中文字体
# ---------------------------------------------------------------------------
for _p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc",
           r"C:\Windows\Fonts\simhei.ttf"):
    if os.path.exists(_p):
        try:
            font_manager.fontManager.addfont(_p)
        except Exception:
            pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------------------
# 全局样式
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.9,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.5,
    "font.size": 11,
})

FIG_DIR = "figures"
RESULT_DIR = "results"

# 方法展示顺序、配色、线型（配色选色盲友好的 Set2/tab10 组合，并突出本文方法）
METHOD_STYLE = {
    "zero":        dict(label="Zero 零填充",     color="#9e9e9e", ls="--", lw=1.6, marker="o"),
    "mean":        dict(label="Mean 均值填充",   color="#c5b0d5", ls="--", lw=1.6, marker="s"),
    "linear":      dict(label="Linear 线性插值", color="#2ca02c", ls="-",  lw=1.8, marker="o"),
    "knn":         dict(label="kNN 时间近邻",     color="#9467bd", ls="-",  lw=1.8, marker="D"),
    "itersvd":     dict(label="IterSVD 迭代补全",color="#8c564b", ls="-", lw=1.6, marker="v"),
    "ridge_delay": dict(label="Ridge-Delay",     color="#17becf", ls="-",  lw=1.8, marker="^"),
    "FPRM":        dict(label="FPRM 原文",       color="#1f77b4", ls="-",  lw=3.0, marker="o"),
    "DFCFPRM":     dict(label="DFC-FPRM 本文",   color="#d62728", ls="-",  lw=3.0, marker="*"),
}
METHOD_ORDER = list(METHOD_STYLE.keys())
EMPHASIS = {"FPRM", "DFCFPRM"}

MECH_TITLES = {"point": "随机点缺失 (MCAR)",
               "block": "连续块缺失 (Block)",
               "dim":   "整维缺失 (Dim-Omitted)"}


def load_all_rows() -> list[dict]:
    rows = []
    for path in sorted(glob.glob(os.path.join(RESULT_DIR, "*.csv"))):
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                for k in ("rate", "RMSE", "Corr", "M_RMSE", "M_Corr",
                          "train_time", "predict_time"):
                    if k in r and r[k] not in ("", "nan"):
                        try:
                            r[k] = float(r[k])
                        except ValueError:
                            r[k] = np.nan
                    elif k in r:
                        r[k] = np.nan
                rows.append(r)
    return rows


def grouped(rows, mech, metric):
    """{method: (rates[], values[])} 按 rate 排序；跳过非数值。"""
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


# ---------------------------------------------------------------------------
# 通用分面折线图
# ---------------------------------------------------------------------------
def panel_metric(rows, metric, fname, ylabel, logy=True, ylim=None):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharey=True, dpi=200)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.90, bottom=0.27, wspace=0.10)
    for ax, mech in zip(axes, ("point", "block", "dim")):
        g = grouped(rows, mech, metric)
        order = [m for m in METHOD_ORDER if m in g]
        for m in order:
            xs, ys = g[m]
            st = METHOD_STYLE[m]
            is_emp = m in EMPHASIS
            ax.plot(xs, ys,
                    label=st["label"], color=st["color"], ls=st["ls"],
                    lw=st["lw"], marker=st["marker"], ms=(9 if is_emp else 5.5),
                    mfc=st["color"], mec="white" if is_emp else st["color"],
                    mew=1.2, zorder=(5 if is_emp else 3),
                    solid_capstyle="round")
        ax.set_title(MECH_TITLES[mech], pad=8)
        ax.set_xticks([10, 30, 50, 70])
        ax.set_xlim(7, 73)
        if logy:
            ax.set_yscale("log")
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(axis="y", color="#e6e6e6", lw=0.9, zorder=0)
        ax.grid(axis="x", visible=False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(ylabel)
    fig.supxlabel("缺失比例 (%)", y=0.145, fontsize=12)
    # 单一图例放在图下方（两行）
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.005), columnspacing=1.6,
               handlelength=2.6, handletextpad=0.6)
    out = os.path.join(FIG_DIR, fname)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


# ---------------------------------------------------------------------------
# 运行时间对比图（双面板：推断耗时 / 训练耗时）
# ---------------------------------------------------------------------------
def fig_runtime(rows, fname):
    # 聚合均值
    agg_tr = defaultdict(lambda: [0.0, 0])   # method -> [sum, n]
    agg_pr = defaultdict(lambda: [0.0, 0])
    for r in rows:
        if not r.get("method"):
            continue
        m = r["method"]
        for key, tgt in (("train_time", agg_tr), ("predict_time", agg_pr)):
            v = r.get(key, np.nan)
            if np.isfinite(v):
                tgt[m][0] += v
                tgt[m][1] += 1
    names = [m for m in METHOD_ORDER if m in agg_pr]
    tr_avg = np.array([agg_tr[n][0] / max(agg_tr[n][1], 1) for n in names])
    pr_avg = np.array([agg_pr[n][0] / max(agg_pr[n][1], 1) for n in names])

    # 推断耗时升序排列（保证两面板 y 轴一致、美观）
    order = np.argsort(pr_avg)
    names = [names[i] for i in order]
    pr_avg = pr_avg[order]
    tr_avg = tr_avg[order]

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(13.5, 5.0), dpi=200, constrained_layout=True,
        gridspec_kw={"width_ratios": [1.25, 1.0]})

    # ---- 左：推断耗时（对数轴） ----
    y = np.arange(len(names))
    colors = [METHOD_STYLE[n]["color"] for n in names]
    axL.barh(y, pr_avg, color=colors, edgecolor="white", height=0.6, zorder=3)
    axL.set_yticks(y)
    axL.set_yticklabels([METHOD_STYLE[n]["label"] for n in names], fontsize=10.5)
    axL.set_xscale("log")
    axL.set_xlabel("平均推断耗时（秒）", fontsize=11.5)
    axL.set_title("推断（推理）耗时", pad=9, fontweight="bold")
    axL.grid(axis="x", color="#e6e6e6", lw=0.9, zorder=0)
    axL.grid(axis="y", visible=False)
    for s in ("top", "right"):
        axL.spines[s].set_visible(False)
    for yi, v in zip(y, pr_avg):
        axL.text(v * 1.18, yi, f"{v:.4g}s", va="center", fontsize=9.5, color="#333333")
    axL.set_xlim(pr_avg.min() * 0.5, pr_avg.max() * 7)

    # ---- 右：训练耗时（线性轴，仅训练型方法有值） ----
    axR.barh(y, tr_avg, color=colors, edgecolor="white", height=0.6, zorder=3)
    axR.set_yticks([])
    axR.set_xlabel("平均训练耗时（秒）", fontsize=11.5)
    axR.set_title("训练耗时", pad=9, fontweight="bold")
    axR.grid(axis="x", color="#e6e6e6", lw=0.9, zorder=0)
    axR.grid(axis="y", visible=False)
    for s in ("top", "right"):
        axR.spines[s].set_visible(False)
    for yi, v in zip(y, tr_avg):
        if v > 0:
            axR.text(v * 1.05, yi, f"{v:.1f}s", va="center", fontsize=10,
                     color="#333333", fontweight="bold")
        else:
            axR.text(axR.get_xlim()[1] * 0.5, yi, "无需训练",
                     va="center", ha="left", fontsize=9.5, color="#999999")
    axR.set_xlim(0, tr_avg.max() * 1.45)

    fig.suptitle("各方法平均运行时间对比", y=1.02, fontsize=14, fontweight="bold")
    out = os.path.join(FIG_DIR, fname)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    rows = load_all_rows()
    print(f"loaded {len(rows)} rows from results/*.csv")
    print("mechs:", sorted({r['mech'] for r in rows}),
          "methods:", sorted({r['method'] for r in rows}))

    panel_metric(rows, "M_RMSE", "fig1_mrmse_vs_rate.png",
                 "M-RMSE（仅缺失位，对数轴）", logy=True)
    panel_metric(rows, "RMSE", "fig2_rmse_vs_rate.png",
                 "RMSE（全序列，对数轴）", logy=True)
    panel_metric(rows, "M_Corr", "fig3_corr_vs_rate.png",
                 "M-Corr（缺失位相关系数）", logy=False, ylim=(-0.02, 1.02))
    fig_runtime(rows, "fig4_runtime.png")


if __name__ == "__main__":
    main()
