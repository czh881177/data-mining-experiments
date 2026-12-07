# -*- coding: utf-8 -*-
"""
CPU 训练耗时基准实验 (arXiv 学术论文数据集) — 可分阶段运行
纯 CPU 环境下经典模型训练基线测试
环境: np_openblas (conda, Python 3.9, OpenBLAS)
用法:
  python benchmark.py cls   # 分类计时 (RF / LogReg / MLP)
  python benchmark.py reg   # 回归计时 (RFR / HGBR)
  python benchmark.py clu   # 聚类计时 (Louvain 30K)
  python benchmark.py full  # 全量 RF 分类
  python benchmark.py all   # 全部(不推荐, 耗时很长)
日志追加写入 benchmark.log
"""
import os
# 限制 BLAS/数值线程数, 避免多线程过饱和拖垮主机(本机 32 逻辑核)
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")

import time
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingRegressor)
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, r2_score
import networkx as nx

BASE = r"D:\code\KDD\arxiv"
SUB  = 50000
CLUSTER_N = 30000

STAGE = (sys.argv[1] if len(sys.argv) > 1 else "all").lower()

LOGF = open(os.path.join(BASE, "benchmark.log"), "a", buffering=1, encoding="utf-8")

def log(m):
    print(m, flush=True)
    LOGF.write(m + "\n")
    LOGF.flush()

log(f"\n===== 运行阶段 {STAGE} | 本机逻辑核数 {os.cpu_count()} | OMP={os.environ['OMP_NUM_THREADS']} =====")

# ============ 数据载入与抽样 (各阶段共享) ============
t0 = time.time()
X = pd.read_csv(f"{BASE}/raw/node-feat.csv.gz",
                compression="gzip", header=None).to_numpy(np.float32)
y = pd.read_csv(f"{BASE}/raw/node-label.csv.gz",
                header=None).to_numpy().ravel().astype(int)
year = pd.read_csv(f"{BASE}/raw/node_year.csv.gz",
                   header=None).to_numpy().ravel().astype(float)
log(f"载入 {X.shape[0]}x{X.shape[1]}, 用时 {time.time()-t0:.1f}s, 类别数 {len(np.unique(y))}")

rs = np.random.RandomState(42)
idx = rs.choice(X.shape[0], SUB, replace=False)
Xs, ys, yr = X[idx], y[idx], year[idx]
tr, te = train_test_split(np.arange(SUB), test_size=0.3,
                          stratify=ys, random_state=42)
scaler = StandardScaler()
Xs_tr64 = scaler.fit_transform(Xs[tr].astype(np.float64))
Xs_te64 = scaler.transform(Xs[te].astype(np.float64))
log(f"抽样 {SUB}: 训练 {len(tr)} / 测试 {len(te)}")


def bench(clf, Xtr, ytr, Xte, yte, name, n_jobs_list, score_fn=None):
    for nj in n_jobs_list:
        try:
            clf.set_params(n_jobs=nj)
        except (ValueError, TypeError):
            pass
        t = time.time(); clf.fit(Xtr, ytr); fit = time.time() - t
        t = time.time(); p = clf.predict(Xte); pred = time.time() - t
        sc = ""
        if score_fn is not None:
            sc = f"| {score_fn.__name__}={score_fn(yte, p):.3f}"
        log(f"{name} n_jobs={nj}: 训练 {fit:.1f}s | 推理 {pred:.2f}s {sc}")


def tree_diag(rf):
    nodes = [t.tree_.node_count for t in rf.estimators_]
    depth = [t.tree_.max_depth for t in rf.estimators_]
    return f"平均节点数 {np.mean(nodes):.0f}, 平均深度 {np.mean(depth):.1f}"


# ============ STEP 3 · 分类计时 ============
if STAGE in ("cls", "all"):
    log("== STEP3 分类计时 ==")
    rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=5,
                                random_state=42)
    bench(rf, Xs[tr], ys[tr], Xs[te], ys[te], "RF-150树分类",
          [1, 2, 4], score_fn=accuracy_score)
    log("分类树诊断: " + tree_diag(rf))

    lr = LogisticRegression(solver="saga", max_iter=300, tol=1e-3,
                            C=0.1, random_state=42)
    bench(lr, Xs_tr64, ys[tr], Xs_te64, ys[te], "LogReg-saga分类",
          [1, 2, 4], score_fn=accuracy_score)

    mlp = MLPClassifier(hidden_layer_sizes=(128,), learning_rate_init=3e-4,
                        alpha=1e-3, early_stopping=True, random_state=42)
    bench(mlp, Xs_tr64, ys[tr], Xs_te64, ys[te], "MLP-128隐层分类",
          [1], score_fn=accuracy_score)

# ============ STEP 4 · 回归计时 ============
if STAGE in ("reg", "all"):
    log("== STEP4 回归计时 ==")
    rfr = RandomForestRegressor(n_estimators=150, max_features="sqrt",
                                min_samples_leaf=5, random_state=42)
    bench(rfr, Xs[tr], yr[tr], Xs[te], yr[te], "RFR-150树回归",
          [1, 2, 4], score_fn=r2_score)
    log("回归树诊断: " + tree_diag(rfr))

    hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                        n_iter_no_change=20, random_state=42)
    bench(hgb, Xs[tr], yr[tr], Xs[te], yr[te], "HGBR回归",
          [1], score_fn=r2_score)

# ============ STEP 5 · 聚类计时 (Louvain) ============
if STAGE in ("clu", "all"):
    log("== STEP5 聚类计时 Louvain ==")
    edge = pd.read_csv(f"{BASE}/raw/edge.csv.gz",
                       compression="gzip", header=None).to_numpy().astype(int)
    G = nx.Graph()
    G.add_edges_from(edge.tolist())
    sub_nodes = set(rs.choice(X.shape[0], CLUSTER_N, replace=False))
    Gsub = G.subgraph(sub_nodes).copy()
    log(f"子图: {Gsub.number_of_nodes()} 节点, {Gsub.number_of_edges()} 边")
    t = time.time()
    comm = nx.community.louvain_communities(Gsub, seed=42)
    clu = time.time() - t
    mod = nx.community.modularity(Gsub, comm)
    log(f"Louvain 30K节点: {clu:.1f}s | 社区数 {len(comm)} | 模块度 {mod:.3f}")

# ============ STEP 6 · 全量 RF 分类 ============
if STAGE in ("full", "all"):
    log("== STEP6 全量 RF 分类 ==")
    ftr, fte = train_test_split(np.arange(X.shape[0]), test_size=0.2,
                                stratify=y, random_state=42)
    rff = RandomForestClassifier(n_estimators=150, min_samples_leaf=5,
                                 n_jobs=2, random_state=42)
    t = time.time(); rff.fit(X[ftr], y[ftr]); fit = time.time() - t
    t = time.time(); p = rff.predict(X[fte]); pred = time.time() - t
    acc = accuracy_score(y[fte], p)
    log(f"全量RF n_jobs=2: 训练 {fit:.1f}s | 推理 {pred:.2f}s | "
        f"acc={acc:.3f} (训练 {len(ftr)}/测试 {len(fte)})")

log(f"阶段 {STAGE} 完成")
LOGF.close()
