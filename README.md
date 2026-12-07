# 数据挖掘课程实验合集

天津大学《数据挖掘》课程的三组实验，覆盖图数据 CPU 基准、缺失动力学系统恢复与信息茧房（推荐系统）建模。

## 实验一：ogbn-arxiv 纯 CPU 训练耗时基准（`arxiv/`）

不追求精度上限，建立可量化、可复现的**时间成本基线**。在 ogbn-arxiv（169,343 节点 × 128 维、116 万引用边）上覆盖三类任务、六个模型：

- 多分类：RandomForest / MLP / LogisticRegression(saga)
- 回归（预测发表年份）：RandomForest / HistGradientBoosting
- 图社区发现：networkx Louvain

统一计时口径（只包裹 `fit`/`predict`）、固定种子 42，扫描 `n_jobs` 1/2/4。结论：随机森林近线性加速（4 线程 3.6×–4.0×），saga 线性模型吃不到多线程红利；MLP 以 9.4 s 取得最高分类精度（0.547）。详见 `arxiv/CPU训练耗时基准实验报告.md`。

## 实验二：缺失动力学系统数据恢复 FPRM（`exp-1/`）

复现并改进 Nature Communications (2026)《Dynamics-informed machine learning for recovering extensive missing systems dynamics》：

- **FPRM（全-部分重构映射）**：延迟坐标状态空间重构 + 共享权重解码器，在嵌入空间学习可观测/不可观测分量间的动力学映射
- **自监督再掩蔽**：训练时在已观测位置再随机遮蔽，迫使模型真正推断隐含分量而非照抄输入
- **DFCFPRM 改进**：频域谱一致性约束 + 多尺度延迟嵌入 + 物理平滑先验
- 全程 **numpy 手写前向/反向**（不依赖 torch/scipy），梯度正确性由有限差分（`test_correctness.py`）保证
- 含完整消融实验（`experiments/run_ablation.py`）与论文级图表

## 实验三：信息茧房自适应信息动力学（`exp-2/`）

复现 Nature Machine Intelligence (2023) 自适应信息动力学模型：

- 用户内在偏好（Dirichlet）、Boltzmann/softmax 推荐概率、Langevin 方程更新算法观测偏好
- 基于相对信息熵的三态判定：多样化 / 部分茧房 / 深度茧房（s < 0.5）
- 复现并对比不同匹配强度 β 下的茧房演化，实验展示深度茧房占比可由 72% 降至 0% 的干预效果

## 目录结构

```
arxiv/    CPU 训练耗时基准（benchmark.py + 数据 + 报告）
exp-1/    FPRM 数据恢复（src 核心实现 + experiments + 结果图表）
exp-2/    信息茧房推荐（src 模型 + 复现/对比脚本 + 图表）
```
