"""改进方法(EAT) vs 原文模型对比实验。

覆盖报告"实验结果"要求的维度：
  1. 信息多样性：平均相对熵 s、多样态/部分茧房/深度茧房用户占比
  2. 时间演化：s(t) 曲线（改进是否抑制熵下滑）
  3. 过度/欠推荐：r_o / r_u
  4. 不同参数设置下的鲁棒性：多组 β、σ 下对比
  5. 运行时间对比

输出：results/compare_*.csv + figures/compare_*.png
"""
from __future__ import annotations

import csv
import os
import sys
import time
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.model import (AdaptiveInfoModel, classify_state, state_names,
                       entropy, relative_entropy, _topics_probs)
from src.eat import EATAdaptiveModel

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
                     "grid.color": "#e8e8e8", "grid.linewidth": 0.9})

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figures")
RES = os.path.join(BASE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


# ---------------------------------------------------------------------------
# 过度/欠推荐指标（论文定义）
# ---------------------------------------------------------------------------
def over_under_reco(m, rec_topics, n_topics):
    """每个用户在当前推荐集合上的过度推荐 r_o 与欠推荐 r_u。"""
    U, R = rec_topics.shape
    r_o = np.zeros(U)
    r_u = np.zeros(U)
    for i in range(U):
        p = np.bincount(rec_topics[i], minlength=n_topics).astype(float)
        p = p / max(p.sum(), 1e-12)
        r_o[i] = np.clip(p - m.x[i], 0, None).sum()
        r_u[i] = np.clip(m.x[i] - p, 0, None).sum()
    return r_o, r_u


# ---------------------------------------------------------------------------
# 单次运行：统一收集指标
# ---------------------------------------------------------------------------
def run_once(cls, users=200, steps=500, seed=0, **kw):
    t0 = time.perf_counter()
    m = cls(n_users=users, seed=seed, **kw)
    res = m.run(n_steps=steps)
    s_hist, topics_hist = res[0], res[1]           # 兼容 2 元/3 元返回
    train_time = time.perf_counter() - t0
    rec_topics = topics_hist[-1]
    s_final = relative_entropy(m.u, m.x, _topics_probs(rec_topics, m.n_topics))
    states = classify_state(s_final)
    r_o, r_u = over_under_reco(m, rec_topics, m.n_topics)
    return dict(model=m, s_final=s_final, states=states,
                s_hist=s_hist, r_o=r_o, r_u=r_u, train_time=train_time)


# ---------------------------------------------------------------------------
# 主对比：一组默认参数 + 多组鲁棒性参数
# ---------------------------------------------------------------------------
def compare_table(seed=0, users=200, steps=500):
    configs = [
        ("默认(β=4,|γ-|=0.3,σ=0.04)",
         dict(beta=4.0, gamma_pos=1.0, gamma_neg=-0.3, sigma=0.04)),
        ("强匹配(β=7)",
         dict(beta=7.0, gamma_pos=1.0, gamma_neg=-0.3, sigma=0.04)),
        ("高探索(σ=0.08)",
         dict(beta=4.0, gamma_pos=1.0, gamma_neg=-0.3, sigma=0.08)),
        ("强负反馈(|γ-|=0.6)",
         dict(beta=4.0, gamma_pos=1.0, gamma_neg=-0.6, sigma=0.04)),
    ]
    rows = []
    for tag, kw in configs:
        base = run_once(AdaptiveInfoModel, users=users, steps=steps,
                        seed=seed, **kw)
        eat = run_once(EATAdaptiveModel, users=users, steps=steps, seed=seed, **kw)
        for name, r in (("原文模型", base), ("EAT_改进", eat)):
            counts = np.bincount(r["states"], minlength=3)
            rows.append(dict(
                config=tag, method=name,
                s_mean=float(r["s_final"].mean()),
                s_std=float(r["s_final"].std()),
                div=counts[0], partial=counts[1], deep=counts[2],
                r_o=float(r["r_o"].mean()), r_u=float(r["r_u"].mean()),
                time=float(r["train_time"])))
    # 写 CSV
    path = os.path.join(RES, "compare_table.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved", path)
    return rows


# ---------------------------------------------------------------------------
# 信息多样性 + IC 占比柱状图
# ---------------------------------------------------------------------------
def fig_diversity(rows):
    methods = ["原文模型", "EAT_改进"]
    ncfg = len({r["config"] for r in rows})
    configs = sorted({r["config"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=200)
    # 左：平均相对熵
    width = 0.36
    x = np.arange(ncfg)
    for k, m in enumerate(methods):
        means = [next(r["s_mean"] for r in rows if r["config"] == c and r["method"] == m)
                 for c in configs]
        axes[0].bar(x + (k - 0.5) * width, means, width, label=m,
                    color=["#1f77b4", "#d62728"][k], zorder=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(configs, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("平均相对信息熵 s")
    axes[0].set_title("信息多样性对比（越高越多样）", fontweight="bold")
    axes[0].axhline(1.0, color="#888", ls="--", lw=1)
    axes[0].legend(frameon=False, fontsize=9)
    for s in ("top", "right"):
        axes[0].spines[s].set_visible(False)
    # 右：深茧房占比
    for k, m in enumerate(methods):
        deeps = [next(r["deep"] / (r["div"] + r["partial"] + r["deep"])
                      for r in rows if r["config"] == c and r["method"] == m)
                 for c in configs]
        axes[1].bar(x + (k - 0.5) * width, deeps, width, label=m,
                    color=["#1f77b4", "#d62728"][k], zorder=3)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(configs, rotation=20, ha="right", fontsize=8.5)
    axes[1].set_ylabel("深度信息茧房用户占比")
    axes[1].set_title("深度信息茧房抑制效果", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=9)
    for s in ("top", "right"):
        axes[1].spines[s].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG, "compare_diversity.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


# ---------------------------------------------------------------------------
# 时间演化：原文 vs 改进（在强匹配 β=7 的茧房场景下，展示改进的关键价值）
# ---------------------------------------------------------------------------
def fig_time_evolution(users=200, steps=500):
    for tag, kw in [("β=4", dict(beta=4.0)), ("β=7", dict(beta=7.0))]:
        base = run_once(AdaptiveInfoModel, users=users, steps=steps,
                        gamma_pos=1.0, gamma_neg=-0.3, sigma=0.04, **kw)
        eat = run_once(EATAdaptiveModel, users=users, steps=steps,
                       gamma_pos=1.0, gamma_neg=-0.3, sigma=0.04, **kw)
        fig, ax = plt.subplots(figsize=(7.5, 4), dpi=200)
        t = np.arange(len(base["s_hist"]))
        for r, lab, c in ((base, "原文模型", "#1f77b4"),
                          (eat, "EAT 改进", "#d62728")):
            m = r["s_hist"].mean(axis=1)
            ax.plot(t, m, label=lab, lw=2.2, color=c)
        ax.set_xlabel("时间步 t")
        ax.set_ylabel("平均相对信息熵 s")
        ax.set_title(f"信息熵时间演化：原文 vs 改进（{tag}）", fontweight="bold")
        ax.legend(frameon=False, fontsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        out = os.path.join(FIG, f"compare_time_evolution_{tag.replace('β','beta')}.png")
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("saved", out)


# ---------------------------------------------------------------------------
# 过度/欠推荐对比（强匹配 β=7 场景）
# ---------------------------------------------------------------------------
def fig_over_under(users=300, steps=500):
    kw = dict(beta=7.0, gamma_pos=1.0, gamma_neg=-0.3, sigma=0.04)
    base = run_once(AdaptiveInfoModel, users=users, steps=steps, **kw)
    eat = run_once(EATAdaptiveModel, users=users, steps=steps, **kw)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    x = np.arange(4)
    vals = [base["r_o"].mean(), eat["r_o"].mean(),
            base["r_u"].mean(), eat["r_u"].mean()]
    colors = ["#1f77b4", "#4c86c8", "#d62728", "#e0687a"]
    labels = ["原文 过度推荐", "EAT 过度推荐", "原文 欠推荐", "EAT 欠推荐"]
    ax.bar(x, vals, 0.55, color=colors, zorder=3)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("指标均值")
    ax.set_title("过度/欠推荐程度对比（β=7 强匹配）", fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG, "compare_over_under.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def main():
    rows = compare_table()
    fig_diversity(rows)
    fig_time_evolution()
    fig_over_under()
    print("\n=== 对比结果表 ===")
    for r in rows:
        print(f"  {r['config']:28s} {r['method']:10s} "
              f"s={r['s_mean']:.3f}±{r['s_std']:.2f} "
              f"deep%={r['deep']/(r['div']+r['partial']+r['deep'])*100:.1f} "
              f"r_o={r['r_o']:.3f} r_u={r['r_u']:.3f} t={r['time']:.1f}s")


if __name__ == "__main__":
    main()
