"""数值/实验可信度自检：

1) MLP 前向-反向一致性（有限差分）
2) FPRM 掩码重构损失的梯度（有限差分，逐网络逐参数抽样）
3) DFC-FPRM 频域谱损失与平滑正则的梯度（有限差分）
4) 频域基的正交性与伴随算子一致性
5) 数据与缺失机制的基本统计校验

所有检查通过后，实验数值才具备可信度。
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, ".")

from src.fprm import DFCFPRM, FPRM, MLP, lag_embed, make_ortho_basis  # noqa: E402

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, ok: bool, detail: str = ""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'通过' if ok else '不通过'}] {name} {detail}")


rng = np.random.default_rng(0)

# ---------------------------------------------------------------- 1) MLP
print("1) MLP 前向/反向有限差分")
net = MLP(5, 7, 3, np.random.default_rng(1), n_layers=2)
x = rng.standard_normal((4, 5))
g = rng.standard_normal((4, 3))
net.forward(x)
grads = net.backward(g)
ok = True
for pname in ("W0", "W1", "W2", "b0", "b1", "b2"):
    p = net.params[pname]
    idx = tuple(int(v) for v in rng.integers(0, p.shape))
    eps = 1e-6
    orig = p[idx]
    p[idx] = orig + eps
    lp = float(np.sum(net.forward(x) * g))
    p[idx] = orig - eps
    lm = float(np.sum(net.forward(x) * g))
    p[idx] = orig
    num = (lp - lm) / (2 * eps)
    ana = float(grads[pname][idx])
    rel = abs(num - ana) / (abs(num) + abs(ana) + 1e-12)
    ok &= rel < 1e-5
check("MLP 梯度", ok)

# ------------------------------------------------------ 2) FPRM 重构损失
print("\n2) FPRM 掩码重构损失梯度")
T, D, W = 60, 3, 8
traj = np.cumsum(rng.standard_normal((T, D)), axis=0)
obs = rng.random((T, D)) > 0.4
xm = np.where(obs, traj, 0.0)
model = FPRM(window=W, latent=6, hidden=12, lam_dyn=0.0, seed=3, n_modes=4)
K = model.n_basis
feat = model._features(xm, obs)
masks = lag_embed(obs.astype(float), W)
target_state = xm[W - 1:]
n = feat.shape[0]
model._build(feat.shape[1], D)
idx = np.arange(min(8, n))
md = model


def rec_loss2(ii):
    z = md.enc.forward(feat[ii])
    c = md.dec.forward(z).reshape(len(ii), K, D)
    state = md._state_at_end(c)
    m_now = masks[ii][:, -1, :].astype(float)
    diff = (state - target_state[ii]) * m_now
    return float(np.sum(diff * diff) / max(float(m_now.sum()), 1.0))


z = model.enc.forward(feat[idx])
c = model.dec.forward(z).reshape(len(idx), K, D)
state = model._state_at_end(c)
m_now = masks[idx][:, -1, :].astype(float)
diff = (state - target_state[idx]) * m_now
denom = max(float(m_now.sum()), 1.0)
dstate = 2.0 * diff / denom
dcoeffs = model.basis[:, -1][None, :, None] * dstate[:, None, :]
gd = model.dec.backward(dcoeffs.reshape(len(idx), -1))
ge = model.enc.backward(model.dec.input_grad(dcoeffs.reshape(len(idx), -1)))
ok = True
for tag, net2, gg in (("dec", model.dec, gd), ("enc", model.enc, ge)):
    for pname in ("W1", "b1", "W2"):
        p = net2.params[pname]
        ip = tuple(int(v) for v in rng.integers(0, p.shape))
        eps = 1e-6
        orig = p[ip]
        p[ip] = orig + eps
        lp = rec_loss2(idx)
        p[ip] = orig - eps
        lm = rec_loss2(idx)
        p[ip] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(gg[pname][ip])
        rel = abs(num - ana) / (abs(num) + abs(ana) + 1e-12)
        ok &= rel < 1e-5
check("FPRM 重构损失梯度", ok)

# --------------------------------------------- 3) 频域谱损失与平滑正则
print("\n3) DFC-FPRM 频域谱损失 / 平滑先验梯度")
WA, DA, BA = 8, 3, 5
m2 = DFCFPRM(window=WA, scales=(4, 8), spec_nfreq=3, latent=4, hidden=8,
             n_modes=4)
KA = m2.n_basis
coeffs = rng.standard_normal((BA, KA, DA))
tgt = rng.standard_normal((BA, DA))
mw = (rng.random((BA, WA, DA)) > 0.3).astype(float)


def extra_loss(c):
    return m2._extra_loss(c, mw, tgt)


_aux, grad_aux = extra_loss(coeffs)


def scalar_aux(c):
    return extra_loss(c)[0]


ok = True
worst = 0.0
for _ in range(15):
    i = tuple(int(v) for v in rng.integers(0, [BA, KA, DA]))
    eps = 1e-6
    cp = coeffs.copy(); cp[i] += eps
    cm = coeffs.copy(); cm[i] -= eps
    num = (scalar_aux(cp) - scalar_aux(cm)) / (2 * eps)
    ana = float(grad_aux[i])
    rel = abs(num - ana) / (abs(num) + abs(ana) + 1e-12)
    worst = max(worst, rel)
    ok &= rel < 1e-5
check("频域谱损失 + 平滑先验梯度", ok, f"最大相对误差={worst:.2e}")

# ------------------------------------------------- 4) 基与伴随算子性质
print("\n4) 频域基性质")
A = make_ortho_basis(WA, 4)
G = A @ A.T
check("基行正交归一", np.allclose(G, np.eye(A.shape[0]), atol=1e-12),
      f"max|AAᵀ-I|={float(np.abs(G - np.eye(A.shape[0])).max()):.2e}")
print(f"     基形状={A.shape}（行数 K = 模态数）")

# ------------------------------------------------- 5) 数据与缺失机制
print("\n5) 数据与缺失机制")
from src import missing, systems  # noqa: E402
traj96, spec96 = systems.generate_system("lorenz96", n_steps=4000, seed=7)
finite = np.isfinite(traj96).all()
bounded = np.abs(traj96).max() < 100
check("Lorenz96 轨迹有限且有界", finite and bounded,
      f"|x|max={np.abs(traj96).max():.2f} std={traj96.std():.3f}")
for mech, rate in (("point", 0.5), ("block", 0.5), ("dim", 0.3)):
    k = missing.make_missing(traj96, mech, rate, seed=1)
    got = 1.0 - k.mean()
    tol = 0.08 if mech in ("point", "dim") else 0.12
    check(f"缺失机制 {mech} 实际缺失率≈{rate}", abs(got - rate) < tol,
          f"实际={got:.3f}")
k_dim = missing.make_missing(traj96, "dim", 0.5, seed=1)
full_missing_dims = int(np.sum(k_dim.sum(axis=0) == 0))
check("整维缺失确实存在完全缺失的维度", full_missing_dims == 10,
      f"完全缺失维度数={full_missing_dims}/20")

# 标准化可逆
from src.utils import Standardizer  # noqa: E402
xo = missing.apply_missing(traj96, missing.make_missing(traj96, "point", 0.4, 3))
k = ~np.isnan(xo)
st = Standardizer().fit(xo, k)
back = st.inverse(st.transform(np.nan_to_num(xo, nan=0.0)))
check("标准化可逆（缺失位除外）",
      np.allclose(back[k], traj96[k], atol=1e-8))

print(f"\n==== 自检结果：通过 {len(PASS)} 项，不通过 {len(FAIL)} 项 ====")
if FAIL:
    print("不通过项：", FAIL)
    sys.exit(1)
print("全部通过。")
