# CPU 训练耗时基准实验报告

> 数据集：ogbn-arxiv（arXiv 学术论文数据集，RELEASE_v1）
> 脚本：`benchmark.py`　日志：`benchmark.log`
> 实验日期：2026-10-29　运行耗时：约 9 分 13 秒（不含数据备份与排查时间）

---

## 一、实验目标与判断

本实验不追求精度上限，而是建立一套**可量化、可复现的「时间成本基线」**，回答两个判断：

1. **可行性边界**：哪些经典模型在纯 CPU 上只需秒级到分钟级即可完成训练？
2. **并行收益**：把 `n_jobs` 从 1 提高到 2、4，训练时间下降多少？哪类模型能吃多线程红利？

实验覆盖三类任务、六个模型：

| 任务 | 模型 | 评价指标 |
|---|---|---|
| 多分类 | RandomForestClassifier、MLPClassifier、LogisticRegression(saga) | Accuracy |
| 数值回归 | RandomForestRegressor、HistGradientBoostingRegressor | R² |
| 图社区发现 | networkx `louvain_communities` | 社区数、模块度 |

---

## 二、环境与数据

### 2.1 运行环境

| 项 | 值 |
|---|---|
| 操作系统 | Windows |
| 硬件 | 32 逻辑核（`os.cpu_count()`），无 GPU 参与 |
| 环境 | conda 环境 `np_openblas`（独立隔离） |
| Python | 3.9.23 |
| numpy | 2.0.2（conda-forge，BLAS 后端 OpenBLAS 3.9.0，`blas=*=openblas`） |
| pandas | 2.3.3 |
| scikit-learn | 1.6.1 |
| networkx | 3.2.1 |
| scipy | 1.13.1 |

环境搭建命令：

```powershell
conda create -n np_openblas -c conda-forge python=3.9 numpy "blas=*=openblas" -y
conda activate np_openblas
conda install pandas scikit-learn networkx -y
```

### 2.2 数据

| 文件（`raw/`） | 内容 | 规模 |
|---|---|---|
| `node-feat.csv.gz` | 节点特征矩阵 X | 169,343 × 128，转 float32 |
| `node-label.csv.gz` | 论文类别标签 y | 40 类 |
| `node_year.csv.gz` | 发表年份（回归目标） | float |
| `edge.csv.gz` | 引用边表（无向图 G） | 1,166,243 条边 |

数据载入（含 gzip 解压与类型转换）耗时 **2.2 s**，不计入任何模型耗时。

### 2.3 三档数据规模安排

| 用途 | 规模 | 划分 |
|---|---|---|
| 分类 / 回归计时 | 种子 42 无放回抽 50,000 条 | 7:3 分层划分 → 训练 35,000 / 测试 15,000 |
| 聚类 | 30,000 节点诱导子图 | 种子 42 |
| 全量分类 | 169,343 全部节点 | 8:2 分层 → 训练 135,474 / 测试 33,869 |

---

## 三、方法与计时口径

### 3.1 模型参数

| 任务 | 模型 | 关键参数 | 线程扫描 |
|---|---|---|---|
| 分类 | RandomForestClassifier | `n_estimators=150`、`min_samples_leaf=5` | 1 / 2 / 4 |
| 分类 | MLPClassifier | `hidden_layer_sizes=(128,)`、`learning_rate_init=3e-4`、`alpha=1e-3`、`early_stopping=True` | 1 |
| 分类 | LogisticRegression | `solver=saga`、`max_iter=300`、`tol=1e-3`、`C=0.1` | 1 / 2 / 4 |
| 回归 | RandomForestRegressor | `n_estimators=150`、`max_features='sqrt'`、`min_samples_leaf=5` | 1 / 2 / 4 |
| 回归 | HistGradientBoostingRegressor | `max_iter=300`、`learning_rate=0.05`、`n_iter_no_change=20` | 1 |
| 聚类 | networkx Louvain | 30K 诱导子图、`seed=42` | — |

### 3.2 三条实现原则

1. **计时口径统一**：`time.time()` 只包裹 `clf.fit()` 与 `clf.predict()`；数据读取、标准化、模型构造均不计入。
2. **日志实时落盘**：`open(..., buffering=1)` 行缓冲 + 逐行 `flush`，进程被中断时已完成结果不丢失。
3. **随机种子固定**：`RandomState(42)` 用于抽样，`random_state=42` 贯穿划分与全部模型，保证结果可复现。

### 3.3 可复现性前提

- 抽样：`RandomState(42).choice(..., 50000, replace=False)`；
- 划分：`train_test_split(..., test_size=0.3, stratify=y, random_state=42)`；
- 标准化：`StandardScaler` **仅在训练集 fit**，测试集只做 `transform`；
- 标准化只作用于 LogReg 与 MLP，树模型不做标准化（无意义开销）。

---

## 四、实验结果

### 4.1 STEP 3 · 分类（50K 抽样）

| 模型 | n_jobs=1 | n_jobs=2 | n_jobs=4 | 推理 (1/2/4, s) | Accuracy |
|---|---|---|---|---|---|
| RF-150 树 | **58.8 s** | 30.7 s | 16.2 s | 0.43 / 0.25 / 0.14 | 0.450 |
| LogReg-saga | **65.6 s** | 65.7 s | 67.9 s | 0.01 / 0.01 / 0.01 | 0.537 |
| MLP-128 隐层 | 9.4 s | — | — | 0.01 | 0.547 |

分类树结构诊断：平均节点数 **6497**，平均深度 **25.3**。

### 4.2 STEP 4 · 回归（50K 抽样，目标 = 发表年份）

| 模型 | n_jobs=1 | n_jobs=2 | n_jobs=4 | 推理 (1/2/4, s) | R² |
|---|---|---|---|---|---|
| RFR-150 树 | **51.1 s** | 28.7 s | 12.9 s | 0.39 / 0.14 / 0.08 | 0.138 |
| HGBR | 5.8 s | — | — | 0.03 | 0.144 |

回归树结构诊断：平均节点数 **7104**，平均深度 **36.6**（明显比分类树更深、更细：回归目标连续，需要更多分裂才能把误差压到叶节点可接受范围）。

### 4.3 STEP 5 · 聚类（Louvain）

| 子图规模 | 耗时 | 社区数 | 模块度 |
|---|---|---|---|
| 30,000 节点 / 34,406 边 | 2.8 s | 11,976 | 0.798 |

### 4.4 STEP 6 · 全量 RF 分类（169,343 样本，8:2）

| 配置 | 训练 | 推理 | Accuracy |
|---|---|---|---|
| n_jobs=2，150 树 | **133.0 s** | 0.70 s | 0.478 |

### 4.5 并行加速比

| 模型 | 1 → 2 线程 | 1 → 4 线程 |
|---|---|---|
| RF 分类 | 1.92× | 3.63× |
| RFR 回归 | 1.78× | 3.96× |
| LogReg-saga | 1.00× | 0.97×（略慢） |

---

## 五、结果分析

### 5.1 并行收益：树模型吃满多线程，线性模型吃不到

- **随机森林（分类 / 回归）**：树之间相互独立，`n_jobs` 提升带来近线性加速，4 线程达到 3.6×–4.0×。推理阶段耗时几乎恒定，因为推理是轻量遍历，线程调度开销占比反而上升。
- **LogisticRegression(saga)**：65.6 → 65.7 → 67.9 s，**加线程无收益甚至略慢**。saga 的耗时由**迭代轮次**决定，与树模型的"任务级并行"结构不同，多线程主要带来内存带宽竞争与调度开销。
- **MLP**：sklearn 实现以单线程为主，9.4 s 由迭代轮次与早停策略决定。

### 5.2 数据规模与耗时近似线性

- 50K 组（训练 35,000）n_jobs=2：30.7 s，约 **0.88 ms/样本**
- 全量组（训练 135,474）n_jobs=2：133.0 s，约 **0.98 ms/样本**
- 样本量 ×3.87 → 耗时 ×4.33，属**近似线性**，可用于训练成本预估。

### 5.3 质量对比：精度与成本不总是同向

| 分类模型 | 训练耗时（n_jobs=1） | Accuracy | 结论 |
|---|---|---|---|
| MLP-128 | 9.4 s | 0.547 | **性价比最高** |
| LogReg-saga | 65.6 s | 0.537 | 精度接近 MLP，但慢 7 倍 |
| RF-150 | 58.8 s | 0.450 | 精度最低且最慢 |

- 全量 RF（0.478）明显优于 50K 抽样 RF（0.450），说明**该数据集下样本量仍是精度瓶颈**，不只是模型容量问题。
- 回归 R² 仅约 0.14，年份难以由 128 维特征线性/浅层还原，属**任务本身难度**，不构成模型失效证据。
- HGBR 用 **1/9 的时间**（5.8 s vs 51.1 s）取得略优的 R²（0.144 vs 0.138），是回归任务的合理首选。

### 5.4 图算法后端瓶颈

- 纯 Python Louvain 在 3 万节点、3.4 万边的**稀疏诱导子图**上仅 2.8 s，可接受；
- 但子图平均度仅 **2.29**，平均每社区约 **2.5 个节点**（11,976 个社区），模块度 0.798 是被"细粒度切分"抬高的，**不能直接作为社区划分质量的结论**；
- 全图（116 万边）场景下，纯 Python 后端仍会成为瓶颈，应换 `igraph` / `python-louvain` 等 C 后端实现。

---

## 六、结论（对应三个支柱判断）

1. **树模型是 CPU 友好主力**：RF 与 HGBR 在纯 CPU 上成本可控且支持多线程并行；LogReg 与浅层 MLP 作为轻量线性/非线性对照基线，其中 MLP 以 9.4 s 取得最高精度。
2. **可比性先于单点精度**：固定种子、统一划分与计时口径后，同一模型在 1/2/4 线程下的 Accuracy/R² 完全一致（0.450 / 0.537 / 0.138），耗时对比因此具有横向可比性。
3. **图算法存在后端瓶颈**：networkx 纯 Python 实现适合小规模子图演示，全量图分析需换 C 后端库。

---

## 七、口径与异常说明

1. 本次耗时**只含** `fit` 与 `predict`；数据载入（2.2 s）、标准化、模型构造均不计入。
2. **硬件前提**：本机 32 逻辑核，与课程「2–4 核笔记本」的结论不可直接混用；本次线程扫描上限为 `n_jobs=4`。
3. **作废数据说明**：实验过程中曾出现同一脚本被**并发启动两份**（PID 37712 / 5636，以及 38312 / 40228），两进程以 `"w"` 模式打开同一日志、写指针互相覆盖，产生了如 `LogReg-saga分类 n_jobs=4: 训练 648.1s` 等交错数字。相关日志已备份为 `benchmark_partial.log`、`benchmark_mixed.log`、`benchmark_mixed2.log`，**其中的耗时数据一律作废**，本报告仅采用单实例干净运行的结果。
4. 结论仅适用于本脚本的数据规模与模型配置；深度神经网络训练、大语言模型推理等任务不属纯 CPU 课堂实验的可行范围。

---

## 八、运行方式

```powershell
# 1. 激活环境（本机 conda 未加入 PATH，使用绝对路径）
& "$env:USERPROFILE\miniconda3\Scripts\conda.exe" activate np_openblas

# 2. 确认 BASE 指向数据根目录，raw 下四张 gzip 文件齐全
#    BASE = r"D:\code\KDD\arxiv"

# 3. 运行（务必只运行一份实例）
cd D:\code\KDD\arxiv
& "$env:USERPROFILE\miniconda3\envs\np_openblas\python.exe" benchmark.py

# 4. 结果同时输出到终端与 benchmark.log
```

> 注意：脚本以 `"w"` 模式打开 `benchmark.log`，**每次运行都会覆盖上一次结果**，需要保留请先重命名备份。

---

## 九、可选的迁移练习

| 练习 | 修改点 | 观察目标 |
|---|---|---|
| 树数量 | `n_estimators` 设为 50 / 150 / 300 | 训练时间是否近似线性增长（每棵树独立训练） |
| 求解器 | LogReg 的 `solver` 由 `saga` 改 `lbfgs` | 耗时、迭代轮次、准确率差异（lbfgs 更快但可能不收敛） |
| 数值后端 | 更换不同 BLAS 后端（OpenBLAS / MKL）重复运行 | 矩阵密集运算段（LogReg、MLP）的时间变化 |

---

## 附录 · 完整原始日志（`benchmark.log`）

```text
本机逻辑核数: 32
== STEP1 载入数据 ==
载入完成 169343 节点 x 128 特征, 用时 2.2s
标签类别数 40, 边数 1166243
== STEP2 抽样与划分 ==
抽样 50000, 训练 35000 / 测试 15000
== STEP3 分类计时 ==
RF-150树分类 n_jobs=1: 训练 58.8s | 推理 0.43s | accuracy_score=0.450
RF-150树分类 n_jobs=2: 训练 30.7s | 推理 0.25s | accuracy_score=0.450
RF-150树分类 n_jobs=4: 训练 16.2s | 推理 0.14s | accuracy_score=0.450
分类树诊断: 平均节点数 6497, 平均深度 25.3
LogReg-saga分类 n_jobs=1: 训练 65.6s | 推理 0.01s | accuracy_score=0.537
LogReg-saga分类 n_jobs=2: 训练 65.7s | 推理 0.01s | accuracy_score=0.537
LogReg-saga分类 n_jobs=4: 训练 67.9s | 推理 0.01s | accuracy_score=0.537
MLP-128隐层分类 n_jobs=1: 训练 9.4s | 推理 0.01s | accuracy_score=0.547
== STEP4 回归计时 ==
RFR-150树回归 n_jobs=1: 训练 51.1s | 推理 0.39s | r2_score=0.138
RFR-150树回归 n_jobs=2: 训练 28.7s | 推理 0.14s | r2_score=0.138
RFR-150树回归 n_jobs=4: 训练 12.9s | 推理 0.08s | r2_score=0.138
回归树诊断: 平均节点数 7104, 平均深度 36.6
HGBR回归 n_jobs=1: 训练 5.8s | 推理 0.03s | r2_score=0.144
== STEP5 聚类计时 Louvain ==
子图: 30000 节点, 34406 边
Louvain 30K节点: 2.8s | 社区数 11976 | 模块度 0.798
== STEP6 全量 RF 分类 ==
全量RF n_jobs=2: 训练 133.0s | 推理 0.70s | acc=0.478 (全量 135474/测试 33869)
== 全部实验完成 ==
```
