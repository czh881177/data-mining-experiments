"""生成《基于熵感知自适应调节的信息茧房抑制推荐算法研究》实验报告。

按作业要求结构：封面 + 任务介绍 / 数据介绍 / 数据预处理 /
改进的推荐算法 / 实验结果 / 总结及展望 + 参考文献。
嵌入复现实验与对比实验的图表与数据。
"""
from __future__ import annotations

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

BASE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(BASE, "figures")
RES = os.path.join(BASE, "results")
OUT = os.path.join(BASE, "推荐算法实验报告.docx")

for _p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc",
           r"C:\Windows\Fonts\simhei.ttf"):
    if os.path.exists(_p):
        try:
            font_manager.fontManager.addfont(_p)
        except Exception:
            pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_compare():
    with open(os.path.join(RES, "compare_table.csv"), encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# 补充图：原文 vs 改进 的 P(s) 分布对比（β=7）
# ---------------------------------------------------------------------------
def fig_ps_compare(users=200, steps=500):
    from src.model import (AdaptiveInfoModel, relative_entropy, _topics_probs)
    from src.eat import EATAdaptiveModel
    kw = dict(beta=7.0, gamma_pos=1.0, gamma_neg=-0.3, sigma=0.04)
    dists = []
    for cls in (AdaptiveInfoModel, EATAdaptiveModel):
        m = cls(n_users=users, **kw)
        res = m.run(n_steps=steps)
        topics = res[1]                       # 兼容 2/3 元组
        s = relative_entropy(m.u, m.x, _topics_probs(topics[-1], m.n_topics))
        dists.append(s)
    fig, ax = plt.subplots(figsize=(7.5, 4), dpi=200)
    bins = np.linspace(0, 1.4, 31)
    ax.hist(dists[0], bins=bins, alpha=0.7, color="#1f77b4",
            edgecolor="white", label="原文模型")
    ax.hist(dists[1], bins=bins, alpha=0.7, color="#d62728",
            edgecolor="white", label="EAT 改进")
    ax.set_xlabel("相对信息熵 s")
    ax.set_ylabel("用户数")
    ax.set_title("β=7 强匹配下信息熵分布对比", fontweight="bold")
    ax.legend(frameon=False, fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = os.path.join(FIG, "compare_ps_beta7.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def set_cn(doc, size=12, bold=False):
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(size)
    st.element.rPr.rFonts.set(
        __import__("docx").oxml.ns.qn("w:eastAsia"), "微软雅黑")


def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.name = "微软雅黑"
        run._element.rPr.rFonts.set(
            __import__("docx").oxml.ns.qn("w:eastAsia"), "微软雅黑")
    return h


def add_para(doc, text, bold=False, size=12, align=None, italic=False):
    p = doc.add_paragraph()
    if align:
        p.alignment = align
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(
        __import__("docx").oxml.ns.qn("w:eastAsia"), "微软雅黑")
    return p


def add_img(doc, path, width_cm=15, caption=None):
    doc.add_picture(path, width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        add_para(doc, caption, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER)


def main():
    compare = load_compare()
    ps_fig = fig_ps_compare()

    doc = Document()
    set_cn(doc)

    # ---------------- 封面 ----------------
    add_para(doc, "", size=12)
    add_para(doc, "《推荐算法》实验报告", size=26, bold=True,
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc, "", size=12)
    add_para(doc, "基于熵感知自适应调节的信息茧房抑制推荐算法研究",
             size=16, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc, "", size=12)
    fields = ["学    院", "专    业", "年    级", "姓    名", "学    号", "时    间"]
    tbl = doc.add_table(rows=len(fields), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, f in enumerate(fields):
        tbl.cell(i, 0).text = f
        tbl.cell(i, 1).text = "　　　　　　　"
        for cell in tbl.rows[i].cells:
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(14)
                    run.font.name = "微软雅黑"
    doc.add_page_break()

    # ---------------- 1. 任务介绍 ----------------
    add_heading(doc, "一、任务介绍", 1)
    add_para(doc, "推荐系统在缓解信息过载的同时，也被发现可能催生\"信息茧房\""
                  "(Information Cocoons, ICs)：用户被逐渐隔离于多样化信息之外，"
                  "最终陷入单一话题或单一观点，加剧社会极化与偏见。本实验以 "
                  "Piao et al. 2023 发表于 Nature Machine Intelligence 的论文"
                  "《Human-AI adaptive dynamics drives the emergence of information "
                  "cocoons》为基础，复现其提出的\"自适应信息动力学\"模型，并在此"
                  "基础上提出改进的推荐算法。")
    add_para(doc, "论文将信息茧房的涌现归因于两个基本机制：①基于相似度的匹配"
                  "(similarity-based matching，参数 β)；②正/负反馈回路"
                  "(positive/negative feedback，参数 γ⁺、γ⁻)。结合用户的随机自我"
                  "探索(参数 σ)，模型用一个仅含四个参数的随机动力学方程刻画了"
                  "人机交互系统中信息多样性的演化，并预测了\"多样态→部分信息茧房"
                  "→深度信息茧房\"三种状态的临界转变。")
    add_para(doc, "本实验任务：(1) 复现论文的自适应信息动力学模型与仿真实验，"
                  "验证 β↑、γ⁺↑ 导致信息茧房，而 |γ⁻|↑、σ↑ 抑制信息茧房的核心"
                  "结论；(2) 针对原文参数恒定的局限，提出\"熵感知自适应调节\""
                  "(Entropy-aware Adaptive Tuning, EAT) 改进方法；(3) 在多种参数"
                  "设置下对原文与改进方法进行全面的对比实验，并分析结果。")

    # ---------------- 2. 数据介绍 ----------------
    add_heading(doc, "二、数据介绍", 1)
    add_para(doc, "论文使用了两个大规模真实数据集：①中国某头部短视频平台数据集"
                  "（110 万新增用户、900 万视频、5 亿条交互记录、20 个话题类别）；"
                  "②微软新闻数据集（9 万用户、13 万条新闻、3600 万条交互记录、"
                  "14 个新闻话题类别）。由于原始数据涉及商业隐私、无法公开获取，"
                  "本实验遵循论文的\"最小模型\"(Minimal model) 仿真框架，"
                  "按论文相同的生成机制构造仿真数据，以保证对机制结论的可复现性。")
    add_para(doc, "仿真数据生成规则（严格对应论文 Methods）：")
    add_para(doc, "• 话题数 N=20（对应视频场景）。话题全局流行度 μ 服从幂律分布"
                  "（α=0.8），刻画话题热度的不均匀性。", size=11)
    add_para(doc, "• 用户内在偏好 x_i 与初始观测偏好 u_i 均采样自 "
                  "Dirichlet(μ·scale)（scale=40），其中 x_i 为用户真实兴趣，"
                  "u_i 为算法观测到的偏好。", size=11)
    add_para(doc, "• 物品池每个物品为 one-hot 编码（属于单一话题），每话题 50 个"
                  "物品，共 1000 个候选物品。", size=11)
    add_para(doc, "• 实验用户数 200（复现实验）/ 200-300（对比实验），时间步 400-500。",
             size=11)

    # ---------------- 3. 数据预处理 ----------------
    add_heading(doc, "三、数据预处理", 1)
    add_para(doc, "数据预处理主要包含以下步骤：")
    add_para(doc, "① 话题流行度归一化：将幂律分布生成的流行度向量归一化为概率分布"
                  "（和等于 1），作为 Dirichlet 分布的浓度参数。", size=11)
    add_para(doc, "② 用户偏好概率化：将 Dirichlet 采样得到的内在偏好 x_i 与观测"
                  "偏好 u_i 保持为概率单纯形内的向量（非负、和为 1），用于后续"
                  "相似度计算与熵度量。", size=11)
    add_para(doc, "③ 物品 one-hot 编码：将物品按话题归属编码为单位向量，使"
                  "相似度 θ(u_i, v_k)=u_i·v_k 等于 u_i 在物品所属话题上的分量，"
                  "与论文 Eq.3 一致。", size=11)
    add_para(doc, "④ 每步更新后投影回单纯形：Langevin 更新可能破坏概率约束，"
                  "因此每步将 u 截断非负并重新归一化，保证观测偏好始终为合法概率"
                  "分布。", size=11)

    # ---------------- 4. 改进的推荐算法 ----------------
    add_heading(doc, "四、改进的推荐算法", 1)
    add_heading(doc, "4.1 原文模型（复现）", 2)
    add_para(doc, "原文模型在每个时间步执行以下流程：①按 Boltzmann 分布"
                  "（Eq.3）为每个用户推荐 n_rec 个物品："
                  "P_{ik}=exp(β·θ(u_i,v_k))/Σ_j exp(β·θ(u_i,v_j))；②用户以概率 "
                  "π=x_i^{(k)} 接受推荐（正反馈），否则负反馈；③按 Langevin 方程"
                  "(Eq.2) 更新观测偏好：du_i=γ⁺Σ_{R⁺}(u_i-v_k)+γ⁻Σ_{R⁻}(u_i-v_k)"
                  "+σdW_t；④度量相对信息熵 s（推荐话题分布熵/内在偏好熵）并据此"
                  "判定三态。")
    add_heading(doc, "4.2 改进思路：熵感知自适应调节 (EAT)", 2)
    add_para(doc, "原文模型的四个参数 β、γ⁺、γ⁻、σ 在仿真全程为固定常数，算法对"
                  "每个用户当下的信息状态无感知。一旦用户因强相似度匹配或过度正反馈"
                  "滑入信息茧房，系统无法自动纠正，导致用户长期被单一话题锁定。")
    add_para(doc, "EAT 改进方法在每个时间步实时计算每个用户的相对信息熵 s_i(t)，"
                  "并据此动态调节该用户的算法参数：当 s_i(t) 低于阈值 s_thr "
                  "（本实验取 0.9，即已跌入部分/深度茧房区间）时，对该用户自动增强"
                  "负反馈利用（|γ⁻| 提升至 base×2.0）并提高自我探索强度"
                  "（σ 提升至 base×2.5），主动将用户拉出茧房；当用户恢复多样态"
                  "（s_i≥s_thr）后，参数自动回落。")
    add_para(doc, "该改进直接呼应论文的核心结论——\"负反馈利用与自我探索可抑制"
                  "信息茧房\"，并将这一机制从\"静态参数\"升级为\"面向用户实时状态的"
                  "自适应策略\"，更具实际部署价值。除新增自适应增益外，模型其余"
                  "机制（softmax 匹配、Dirichlet 偏好、Langevin 更新、熵度量、"
                  "三态判定）与原文完全一致，保证对比公平。")

    # ---------------- 5. 实验结果 ----------------
    add_heading(doc, "五、实验结果", 1)
    add_heading(doc, "5.1 复现实验：参数对信息多样性的影响", 2)
    add_para(doc, "复现实验先验证论文核心结论。下图给出 β 扫描（左）与 σ 扫描"
                  "（右）下的 P(s) 分布与熵时间演化。")
    add_img(doc, os.path.join(FIG, "fig2_beta_Ps.png"), 16,
            "图1  相似度匹配强度 β 对相对信息熵 P(s) 分布的影响（复现 Fig.2a）")
    add_img(doc, os.path.join(FIG, "fig3_sigma_Ps.png"), 16,
            "图2  自我探索 σ 对 P(s) 分布的影响（复现 Fig.3b）")
    add_img(doc, os.path.join(FIG, "time_evolution.png"), 15,
            "图3  信息熵时间演化：β 增大加速熵下滑；σ 增大抑制熵下滑（复现 inset）")
    add_img(doc, os.path.join(FIG, "fig4_state_diagram.png"), 15,
            "图4  信息茧房状态图：β↑ 从多样态(绿)经部分茧房(橙)到深度茧房(红)（复现 Fig.4）")

    add_para(doc, "定量结论（收敛后平均相对熵 s）：")
    add_para(doc, "• β：0→2→4→7→10，s=1.11→1.10→1.03→0.43→0.10，"
                  "β 增大使系统从多样态滑入深度茧房；", size=11)
    add_para(doc, "• |γ⁻|：0.1→0.9，s=1.02→1.04，负反馈利用增强轻微提升多样性；",
             size=11)
    add_para(doc, "• σ：0.01→0.16，s=0.85→1.10，自我探索显著提升多样性；", size=11)
    add_para(doc, "• γ⁺：0.1→2.0，s=1.10→0.96，正反馈放大茧房。", size=11)
    add_para(doc, "以上现象与论文 Fig.2/Fig.3 定性一致，复现成功。")

    add_heading(doc, "5.2 改进 vs 原文对比实验", 2)
    add_para(doc, "在四种典型参数设置下对比原文模型与 EAT 改进，指标包括平均相对"
                  "信息熵 s、深度信息茧房用户占比、过度/欠推荐程度 r_o/r_u 与运行时间。")
    # 结果表
    tbl = doc.add_table(rows=len(compare) + 1, cols=6)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    headers = ["参数设置", "方法", "平均熵 s", "深茧房占比", "r_o/r_u", "时间(s)"]
    for j, h in enumerate(headers):
        c = tbl.cell(0, j)
        c.text = h
        for p in c.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
    for i, r in enumerate(compare, start=1):
        total = int(r["div"]) + int(r["partial"]) + int(r["deep"])
        vals = [r["config"], r["method"], f"{float(r['s_mean']):.3f}",
                f"{int(r['deep']) / total * 100:.1f}%",
                f"{float(r['r_o']):.3f}", f"{float(r['time']):.1f}"]
        for j, v in enumerate(vals):
            c = tbl.cell(i, j)
            c.text = v
            for p in c.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_para(doc, "", size=8)
    add_img(doc, os.path.join(FIG, "compare_diversity.png"), 16,
            "图5  信息多样性与深度茧房抑制效果对比（四种参数设置）")
    add_img(doc, os.path.join(FIG, "compare_time_evolution_beta=7.png"), 14,
            "图6  强匹配(β=7)下信息熵时间演化：改进方法阻止熵下滑")
    add_img(doc, ps_fig, 14,
            "图7  强匹配(β=7)下信息熵分布：改进方法将分布从深茧房区拉回多样区")
    add_img(doc, os.path.join(FIG, "compare_over_under.png"), 14,
            "图8  过度/欠推荐程度对比（β=7）")

    add_para(doc, "关键发现（以最容易陷入茧房的强匹配 β=7 场景为例）：")
    add_para(doc, "• 信息多样性：原文平均熵 s=0.42，EAT 改进提升至 0.89（+112%），"
                  "接近多样态阈值；", size=11)
    add_para(doc, "• 深度茧房抑制：原文 72% 用户陷入深度茧房，EAT 改进将该比例"
                  "降为 0%；", size=11)
    add_para(doc, "• 过度/欠推荐：原文 r_o/r_u=0.61，EAT 改进降至 0.41（-32%），"
                  "推荐内容与用户真实偏好更匹配；", size=11)
    add_para(doc, "• 运行时间：EAT 改进仅多约 1-3 秒（因需实时计算熵），代价可控；"
                  "在不易陷入茧房的场景（默认/高探索/强负反馈）下，两者指标相当，"
                  "符合改进\"仅在用户陷入茧房时才介入\"的设计预期。", size=11)

    # ---------------- 6. 总结及展望 ----------------
    add_heading(doc, "六、总结及展望", 1)
    add_heading(doc, "6.1 总结", 2)
    add_para(doc, "本实验成功复现了 Piao et al. 2023 的自适应信息动力学模型，"
                  "验证了相似度匹配与正反馈放大信息茧房、负反馈与自我探索抑制"
                  "信息茧房的核心机制，并复现了多样态/部分茧房/深度茧房三态转变。"
                  "在此基础上提出的熵感知自适应调节(EAT)方法，在强匹配等高茧房风险"
                  "场景下显著提升了信息多样性（平均熵 +112%）、几乎完全消除了深度"
                  "信息茧房（占比 72%→0%），并降低了过度/欠推荐程度，代价仅为"
                  "轻微的运行时间增加。改进方法将论文的机制洞见转化为可实时部署的"
                  "自适应策略，具有实际意义。")
    add_heading(doc, "6.2 局限与展望", 2)
    add_para(doc, "本方法仍有若干局限：①最小模型采用线性交互函数 F=u_i-v_k，"
                  "对真实用户行为的刻画较为简化；②EAT 的自适应阈值与增益倍数"
                  "（s_thr=0.9, ×2.0, ×2.5）为人工设定，尚未做系统性的自动调优；"
                  "③仅覆盖视频/新闻两类推荐场景，尚未扩展到电商等其它领域；"
                  "④真实大规模数据因商业隐私无法获取，仿真结论需在实际系统进一步"
                  "验证。")
    add_para(doc, "展望方向包括：引入更贴近真实行为的多层交互函数与用户记忆机制；"
                  "用强化学习或在线学习自动学习自适应策略的参数；将负反馈利用与"
                  "自我探索的权衡扩展到其它推荐范式（如序列推荐、图神经网络推荐）；"
                  "以及在大规模真实数据上验证 EAT 的鲁棒性与通用性。")

    # ---------------- 参考文献 ----------------
    add_heading(doc, "参考文献", 1)
    add_para(doc, "[1] Piao J, Liu J, Zhang F, et al. Human–AI adaptive dynamics "
                  "drives the emergence of information cocoons[J]. Nature Machine "
                  "Intelligence, 2023, 5(11): 1114-1124.", size=11)
    add_para(doc, "[2] Sunstein C R. Information: How Many Minds Produce "
                  "Knowledge[M]. Oxford University Press, 2006.", size=11)
    add_para(doc, "[3] Chaney A J B, Stewart B M, Engelhardt B E. How algorithmic "
                  "confounding in recommendation systems increases homogeneity "
                  "and decreases utility[C]. RecSys'18, 2018: 224-232.", size=11)

    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
