"""生成实验报告 DOCX：封面 + 六部分 + 参考文献，自动插入结果表与图表。

读取 results/main.csv、results/ablation.csv 与 figures/*.png。
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Inches

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FIG_DIR = os.path.join(ROOT, "figures")
RESULT_DIR = os.path.join(ROOT, "results")

METHOD_ORDER = ["zero", "mean", "linear", "knn", "itersvd", "ridge_delay",
                "FPRM", "DFCFPRM"]


def load_csv(name):
    p = os.path.join(RESULT_DIR, name)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def set_cn_font(run, size=12, bold=False, name="宋体"):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    r = p.add_run(text)
    size = {1: 16, 2: 14, 3: 12}[level]
    set_cn_font(r, size=size, bold=True, name="黑体")
    p.space_after = Pt(6)
    return p


def add_body(doc, text, size=12, indent=True):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Pt(24)
    p.paragraph_format.line_spacing = 1.5
    r = p.add_run(text)
    set_cn_font(r, size=size, name="宋体")
    return p


def add_figure(doc, path, caption, width=6.0):
    if not os.path.exists(path):
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(path, width=Inches(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(caption)
    set_cn_font(r, size=10.5, name="宋体")


def build_table(doc, header, rows, caption=None):
    if caption:
        c = doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = c.add_run(caption)
        set_cn_font(r, size=10.5, bold=True, name="黑体")
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        cell = t.rows[0].cells[j]
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        set_cn_font(run, size=10, bold=True, name="黑体")
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = t.rows[i + 1].cells[j]
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(v))
            set_cn_font(run, size=10, name="宋体")
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    return t


def f(x, nd=4):
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def main():
    doc = Document()
    # 默认正文字体
    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(12)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    # ---------------- 封面 ----------------
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("《基于动力学先验与频域约束的\n缺失动力系统数据恢复》")
    set_cn_font(r, size=26, bold=True, name="黑体")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("实 验 报 告")
    set_cn_font(r, size=22, bold=True, name="黑体")
    for _ in range(3):
        doc.add_paragraph()
    for label in ("学    院", "专    业", "年    级", "姓    名", "学    号",
                  "时    间"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"{label}：____________________")
        set_cn_font(r, size=14, name="宋体")
    doc.add_page_break()

    main_rows = load_csv("main.csv")
    abl_rows = load_csv("ablation.csv")

    # ---------------- 1 任务介绍 ----------------
    add_heading(doc, "一、任务介绍", 1)
    add_body(doc,
        "本实验基于 Tao Wu 等人发表于 Nature Communications (2026) 的工作"
        "“Dynamics-informed machine learning for recovering extensive missing "
        "systems dynamics”。原文针对混沌动力系统时间序列中存在大面积、结构化缺失"
        "（长时间传感器掉线、部分观测通道长期不可见等极端情形）下的状态恢复问题，"
        "提出全-部分重构映射（Full-Part Reconstruction Mapping, FPRM）：通过状态空间"
        "延迟重构嵌入，把“可观测片段”映射到“完整状态”，并利用观测位上的微同步"
        "（micro-synchronization）把隐含动力学分量牵引出来。")
    add_body(doc,
        "本实验的任务是：(1) 复现原文 FPRM 方法；(2) 在其基础上提出改进算法 "
        "DFC-FPRM（Dynamics-prior + Frequency-constrained FPRM）；"
        "(3) 在合成动力系统上，于多种缺失机制与缺失比例下，与零填充、均值填充、"
        "线性插值、时间 k-NN、迭代 SVD 补全、延迟嵌入岭回归等基线进行系统对比，"
        "采用 RMSE、NRMSE、Pearson 相关系数与运行时间作为评价指标。")

    # ---------------- 2 数据介绍 ----------------
    add_heading(doc, "二、数据介绍", 1)
    add_body(doc,
        "实验采用三类经典混沌动力系统作为数据来源，全部以固定步长 RK4 积分生成，"
        "保证可复现：")
    add_body(doc,
        "(1) Lorenz63：3 维经典混沌系统（σ=10, ρ=28, β=8/3），用于刻画低维多尺度"
        "混沌；", indent=False)
    add_body(doc,
        "(2) Lorenz96：高维耦合强迫系统（本实验取 20 维，F=8），各分量沿周期环"
        "相邻耦合，是缺失数据恢复领域的标准高维基准；", indent=False)
    add_body(doc,
        "(3) Rössler 耦合环：多个 Rössler 振子沿环做扩散耦合，用于检验跨振子耦合"
        "结构下的恢复能力。", indent=False)
    add_body(doc,
        "时间序列划分为互不重叠的训练段（4000 步）与测试段（1000 步），测试段"
        "同样人工制造缺失，用于评价“恢复”能力。三种缺失机制为：随机点缺失（MCAR，"
        "逐元素独立伯努利）、连续块缺失（每维随机撒若干段 5–20 步的连续缺口，模拟"
        "传感器长时间掉线）、整维缺失（随机选取约一定比例的观测通道完全不可见）。")

    # ---------------- 3 数据预处理 ----------------
    add_heading(doc, "三、数据预处理", 1)
    add_body(doc,
        "预处理流程包括：(1) 暂态丢弃——积分后丢弃前 3000 步暂态，仅保留混沌吸引子"
        "上的平稳段；(2) 缺失掩码生成——按上述三种机制与缺失比例（10%–70%）在训练段"
        "与测试段分别生成观测掩码，缺失位置置为 NaN 作为下游统一输入；"
        "(3) 标准化——仅在“已观测”位置上统计各维均值与标准差，做 z-score 标准化，"
        "对完全无观测的退化维退化为 0/1，避免除零；(4) 训练时自监督再掩蔽——在已观测"
        "位置上再随机遮蔽一部分（比例与测试缺失率对齐），使模型无法靠照抄输入完成"
        "重构，必须真正推断隐含分量。")

    # ---------------- 4 改进算法 ----------------
    add_heading(doc, "四、改进的数据恢复算法", 1)
    add_heading(doc, "4.1 原文 FPRM 复现", 2)
    add_body(doc,
        "FPRM 的核心是“延迟窗口 → 状态重构”。对每个以当前时刻为末端的长度 W 延迟"
        "窗口，将缺失置零后的数值与观测指示位拼接为输入特征，经编码器 MLP 映射到"
        "潜状态 z，再经共享权重解码器输出一组正交基（截断 DCT/DST）系数，线性组合"
        "重建整个窗口内的完整轨迹，取窗口末端作为当前状态估计。训练时仅在真实观测位"
        "上计算重构损失（微同步），并附加潜状态的一步演化一致性约束。多视图自监督"
        "再掩蔽 + 重叠窗口平均推断，得到全序列恢复。")
    add_heading(doc, "4.2 本文改进 DFC-FPRM", 2)
    add_body(doc,
        "在与 FPRM 完全相同的网络结构与训练设置下，引入三项改进：")
    add_body(doc,
        "(1) 动力学先验——保留原文的潜状态演化一致性，把混沌系统的短期可预测性"
        "作为正则；", indent=False)
    add_body(doc,
        "(2) 频域谱一致性约束——重构轨迹经正交基投影后的谱系数应与观测数据在基下的"
        "最小二乘投影一致，并按频率加权（低频权重高），由于重构本身由基系数参数化，"
        "该约束可直接作用于系数，计算代价极低且梯度精确；", indent=False)
    add_body(doc,
        "(3) 多尺度延迟嵌入——并联多个不同有效记忆长度的加窗历史（短窗刻画快变、"
        "长窗刻画慢变），并附加物理平滑先验惩罚高阶基模态能量，抑制非物理高频振荡。",
        indent=False)

    # ---------------- 5 实验结果 ----------------
    add_heading(doc, "五、实验结果", 1)
    add_body(doc, "主实验在 Lorenz96（20 维）上，覆盖三种缺失机制与 10%–70% 缺失比例。"
                  "下表汇总各配置下仅缺失位置的 RMSE（M-RMSE，单位与原序列一致）。")

    # 汇总表：按 mech×rate，列方法
    if main_rows:
        systems = sorted(set(r["system"] for r in main_rows))
        syskey = systems[0]
        mechs = ["point", "block", "dim"]
        rates = sorted(set(float(r["rate"]) for r in main_rows))
        mlabel = {"point": "点缺失", "block": "块缺失", "dim": "整维缺失"}
        methods = sorted(set(r["method"] for r in main_rows),
                         key=lambda m: METHOD_ORDER.index(m) if m in METHOD_ORDER else 99)
        header = ["机制", "缺失率"] + [m for m in methods]
        rows_t = []
        for mech in mechs:
            for rate in rates:
                row = [mlabel[mech], f"{int(rate*100)}%"]
                for m in methods:
                    cell = ""
                    for r in main_rows:
                        if r["system"] == syskey and r["mech"] == mech and \
                           abs(float(r["rate"]) - rate) < 1e-9 and r["method"] == m:
                            cell = f(r["M_RMSE"])
                    row.append(cell)
                rows_t.append(row)
        build_table(doc, header, rows_t,
                    caption="表1  各方法在不同缺失机制/比例下的 M-RMSE 对比（越低越好）")
        doc.add_paragraph()

    # 图
    for fn, cap in [
        ("fig1_mrmse_vs_rate.png", "图1  缺失位 RMSE 随缺失比例变化（纵轴对数）"),
        ("fig2_rmse_vs_rate.png", "图2  全序列 RMSE 随缺失比例变化"),
        ("fig3_corr_vs_rate.png", "图3  缺失位 Pearson 相关系数随缺失比例变化"),
        ("fig4_runtime.png", "图4  各方法平均运行时间对比（左：推断耗时；右：训练耗时）"),
    ]:
        add_figure(doc, os.path.join(FIG_DIR, fn), cap, width=6.2)

    # 运行时间表
    if main_rows:
        agg = defaultdict(lambda: [0.0, 0.0, 0])
        for r in main_rows:
            agg[r["method"]][0] += float(r.get("train_time", 0)) + \
                float(r.get("predict_time", 0))
            agg[r["method"]][2] += 1
        row_t = [[m, f(agg[m][0] / max(agg[m][2], 1), 2),
                  str(agg[m][2])] for m in sorted(agg, key=lambda x: METHOD_ORDER.index(x)
                                                  if x in METHOD_ORDER else 99)]
        build_table(doc, ["方法", "平均耗时(秒)", "配置数"], row_t,
                    caption="表2  各方法平均运行时间")
        doc.add_paragraph()

    # 消融
    if abl_rows:
        add_heading(doc, "5.1 消融实验", 2)
        add_body(doc, "为逐项验证 DFC-FPRM 三个改进组件的贡献，在块缺失下做消融，"
                      "所有变体网络结构与训练轮次一致：")
        vnames = []
        for r in abl_rows:
            if r["variant"] not in vnames:
                vnames.append(r["variant"])
        rates = sorted(set(float(r["rate"]) for r in abl_rows))
        header = ["变体"] + [f"{int(x*100)}% M-RMSE" for x in rates]
        rows_t = []
        for v in vnames:
            row = [v]
            for rate in rates:
                cell = ""
                for r in abl_rows:
                    if r["variant"] == v and abs(float(r["rate"]) - rate) < 1e-9:
                        cell = f(r["M_RMSE"])
                row.append(cell)
            rows_t.append(row)
        build_table(doc, header, rows_t, caption="表3  DFC-FPRM 组件消融（M-RMSE）")

    # ---------------- 6 总结 ----------------
    add_heading(doc, "六、总结及展望", 1)
    add_body(doc,
        "本实验复现了基于状态空间延迟重构的 FPRM 缺失动力系统恢复方法，并提出了"
        "融合动力学先验、频域谱一致性约束与多尺度延迟嵌入的改进 DFC-FPRM。实验表明："
        "在随机点缺失、缺失比例较低时，信号局部平滑，线性插值等经典方法已非常有效；"
        "而在连续块缺失与整维缺失等极端、结构化缺失下，经典插值类方法失效，"
        "基于动力学先验的神经恢复方法体现出利用跨分量耦合关系进行推断的优势。")
    add_body(doc,
        "局限性与展望：(1) 受限于纯 NumPy 手写反向传播与单机训练预算，神经方法的"
        "收敛速度与最终精度与原论文（通常基于成熟深度学习框架与更大算力）仍有差距，"
        "训练损失在一定轮次后进入平台期；(2) 整维缺失场景下，若训练段与测试段缺失的"
        "是同一批通道，模型缺乏该通道的任何监督信号，需采用“训练时随机通道子集”的"
        "视图策略才能真正学到跨通道映射；(3) 未来可引入成熟自动微分框架、更大的网络"
        "容量与训练预算，并尝试图神经网络刻画耦合拓扑，进一步提升极端缺失下的恢复精度。")

    # 参考文献
    add_heading(doc, "参考文献", 1)
    p = doc.add_paragraph()
    r = p.add_run(
        "[1] Tao Wu, Xiangyun Gao, Ying Tang, et al. Dynamics-informed "
        "machine learning for recovering extensive missing systems dynamics. "
        "Nature Communications, 2026.")
    set_cn_font(r, size=11, name="宋体")

    out = os.path.join(ROOT, "数据恢复实验报告.docx")
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
