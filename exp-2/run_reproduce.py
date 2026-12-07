"""复现论文 Fig.2/Fig.3/Fig.4：P(s) 分布、时间演化、过度/欠推荐、状态图。

输出（保存到 results/ 与 figures/）：
  fig2_beta_Ps.png          β 扫描下 P(s) 分布（复现 Fig.2a）
  fig2_gammap_Ps.png        γ+ 扫描下 P(s) 分布（复现 Fig.2b）
  fig3_gamman_Ps.png        |γ-| 扫描下 P(s) 分布（复现 Fig.3a）
  fig3_sigma_Ps.png         σ 扫描下 P(s) 分布（复现 Fig.3b）
  fig4_state_diagram.png    状态图（β × |γ-/γ+|，复现 Fig.4）
  time_evolution.png        熵时间演化（不同参数）
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.model import (AdaptiveInfoModel, classify_state, state_names,
                       relative_entropy, _topics_probs)

# 中文字体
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

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

COLORS = {"diversification": "#2ca02c", "partial": "#ff7f0e", "deep": "#d62728"}


# ---------------------------------------------------------------------------
# 单次仿真：记录熵时间演化与最终 P(s)
# ---------------------------------------------------------------------------
def simulate(n_users=200, steps=500, **kw):
    m = AdaptiveInfoModel(n_users=n_users, **kw)
    s_hist, topics_hist = m.run(n_steps=steps)
    # 最终推荐话题分布 → 每个用户的 s
    s_final = relative_entropy(m.u, m.x, _topics_probs(topics_hist[-1], m.n_topics))
    return m, s_hist, s_final


# ---------------------------------------------------------------------------
# P(s) 分布直方图（复现 Fig.2/Fig.3 主图）
# ---------------------------------------------------------------------------
def panel_ps(vals, param_name, fname, users=300, steps=500, fixed=None):
    """fixed: dict of 固定参数（除扫描的以外）。"""
    rows = []
    for v in vals:
        kw = dict(fixed or {})
        kw[param_name] = v
        _, _, s_final = simulate(n_users=users, steps=steps, **kw)
        rows.append((v, s_final))
    fig, axes = plt.subplots(1, len(vals), figsize=(4.2 * len(vals), 3.4),
                             dpi=200, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (v, s) in zip(axes, rows):
        bins = np.linspace(0, 1.6, 41)
        ax.hist(s, bins=bins, color="#4c78a8", edgecolor="white", alpha=0.9)
        ax.set_xlabel("相对信息熵 s")
        ax.set_title(f"{param_name}={v}")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("用户数")
    fig.suptitle(f"P(s) 分布 — 扫描 {param_name}", fontweight="bold", y=1.02)
    fig.tight_layout()
    out = os.path.join(FIG, fname)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


# ---------------------------------------------------------------------------
# 时间演化（复现 inset of Fig.2/Fig.3）
# ---------------------------------------------------------------------------
def time_evolution(fname):
    configs = [
        ("β=0",  dict(beta=0)), ("β=4", dict(beta=4)), ("β=7", dict(beta=7)),
        ("|γ-|=0.1", dict(gamma_neg=-0.1)), ("|γ-|=0.9", dict(gamma_neg=-0.9)),
        ("σ=0.01", dict(sigma=0.01)), ("σ=0.16", dict(sigma=0.16)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=200)
    # 左：β 扫描
    for label, kw in configs[:3]:
        _, s_hist, _ = simulate(n_users=150, steps=400, **kw)
        m = s_hist.mean(axis=1)
        lo = s_hist.mean(axis=1) - 0.5 * s_hist.std(axis=1)
        hi = s_hist.mean(axis=1) + 0.5 * s_hist.std(axis=1)
        t = np.arange(len(m))
        axes[0].plot(t, m, label=label, lw=2)
        axes[0].fill_between(t, lo, hi, alpha=0.15)
    axes[0].set_xlabel("时间步 t")
    axes[0].set_ylabel("相对信息熵 s")
    axes[0].set_title("相似度匹配强度 β 的影响")
    axes[0].legend(frameon=False, fontsize=9)
    # 右：σ 扫描
    for label, kw in configs[5:]:
        _, s_hist, _ = simulate(n_users=150, steps=400, **kw)
        m = s_hist.mean(axis=1)
        t = np.arange(len(m))
        axes[1].plot(t, m, label=label, lw=2)
    axes[1].set_xlabel("时间步 t")
    axes[1].set_ylabel("相对信息熵 s")
    axes[1].set_title("自我探索 σ 的影响")
    axes[1].legend(frameon=False, fontsize=9)
    for s in ("top", "right"):
        axes[0].spines[s].set_visible(False)
        axes[1].spines[s].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG, fname)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


# ---------------------------------------------------------------------------
# 状态图（复现 Fig.4：β × |γ-/γ+| 的 cross-section）
# ---------------------------------------------------------------------------
def state_diagram(fname):
    betas = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
    gneg_ratios = [0.0, 0.1, 0.3, 0.6, 0.9, 1.2]   # |γ-|/γ+ 相对利用率
    gp = 1.0
    grid = np.zeros((len(gneg_ratios), len(betas)), dtype=int)
    for r, ratio in enumerate(gneg_ratios):
        for c, beta in enumerate(betas):
            gn = gp * ratio
            _, _, s_final = simulate(n_users=150, steps=400,
                                     beta=beta, gamma_pos=gp, gamma_neg=-gn,
                                     sigma=0.04)
            states = classify_state(s_final)
            # 多数状态
            grid[r, c] = int(np.bincount(states, minlength=3).argmax())
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=200)
    cmap = plt.cm.colors.ListedColormap(
        [COLORS["diversification"], COLORS["partial"], COLORS["deep"]])
    im = ax.imshow(grid, aspect="auto", origin="lower", cmap=cmap,
                   extent=[betas[0], betas[-1], gneg_ratios[0], gneg_ratios[-1]])
    ax.set_xlabel("相似度匹配强度 β")
    ax.set_ylabel("|gamma-| / gamma+  相对负反馈利用率")
    ax.set_title("信息茧房状态图（复现 Fig.4）", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(state_names())
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG, fname)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def main():
    # Fig.2a
    panel_ps([0, 4, 7], "beta", "fig2_beta_Ps.png",
             fixed=dict(gamma_pos=1.0, gamma_neg=-0.3, sigma=0.04))
    # Fig.2b
    panel_ps([0.1, 0.5, 2.0], "gamma_pos", "fig2_gammap_Ps.png",
             fixed=dict(beta=4.0, gamma_neg=-0.3, sigma=0.04))
    # Fig.3a
    panel_ps([-0.1, -0.3, -0.9], "gamma_neg", "fig3_gamman_Ps.png",
             fixed=dict(beta=4.0, gamma_pos=1.0, sigma=0.04))
    # Fig.3b
    panel_ps([0.04, 0.07, 0.16], "sigma", "fig3_sigma_Ps.png",
             fixed=dict(beta=4.0, gamma_pos=1.0, gamma_neg=-0.3))
    time_evolution("time_evolution.png")
    state_diagram("fig4_state_diagram.png")


if __name__ == "__main__":
    main()
