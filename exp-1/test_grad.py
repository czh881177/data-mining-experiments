"""梯度数值校验 + 小规模性能探针。

1) 用有限差分检查 MLP 的前向/反向是否一致；
2) 用有限差分检查 FPRM 总损失对网络参数的梯度（抽样若干参数）；
3) 报告一次训练/推断耗时，用于设定实验规模。
"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, ".")

from src.fprm import DFCFPRM, FPRM, MLP, embed, embed_targets  # noqa: E402

rng = np.random.default_rng(0)

# ---------------------------------------------------------------- MLP 校验
net = MLP(5, 7, 3, np.random.default_rng(1), n_layers=2)
x = rng.standard_normal((4, 5))
g = rng.standard_normal((4, 3))
out = net.forward(x)
grads = net.backward(g)

loss0 = float(np.sum(out * g))
print("MLP 有限差分校验：")
ok = True
for pname in ("W0", "W1", "W2", "b0", "b1", "b2"):
    p = net.params[pname]
    idx = tuple(rng.integers(0, s) for s in p.shape)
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
    ok &= rel < 1e-4
    print(f"  {pname:3s} 解析={ana:+.6f} 数值={num:+.6f} 相对误差={rel:.2e}")
print("  MLP 梯度：", "通过" if ok else "不通过")

# ------------------------------------------------------------- FPRM 损失校验
def fprm_loss(model, feat, target, mflat, idx):
    z = model.enc.forward(feat[idx])
    rec = model.dec.forward(z)
    diff = (rec - target[idx].reshape(len(idx), -1)) * mflat[idx]
    return float(np.sum(diff * diff) / max(float(mflat[idx].sum()), 1.0))


T, D, W = 60, 3, 8
traj = np.cumsum(rng.standard_normal((T, D)), axis=0)
obs = rng.random((T, D)) > 0.4
x = np.where(obs, traj, 0.0)
model = FPRM(window=W, latent=6, hidden=12, lam_dyn=0.0, seed=3)
feat = embed(x, obs, W)
target = embed_targets(x, W)
mflat = embed(obs.astype(float), obs, W)[:, W * D:]
n = feat.shape[0]
model._build(feat.shape[1], W * D)
idx = np.arange(min(8, n))

# 解析梯度（只取重构项）
z = model.enc.forward(feat[idx])
rec = model.dec.forward(z)
diff = (rec - target[idx].reshape(len(idx), -1)) * mflat[idx]
denom = max(float(mflat[idx].sum()), 1.0)
drec = 2.0 * diff / denom
gd = model.dec.backward(drec)
dz = model.dec.input_grad(drec)
ge = model.enc.backward(dz)

print("\nFPRM 重构损失有限差分校验：")
ok2 = True
for tag, net_, gd_ in (("dec", model.dec, gd), ("enc", model.enc, ge)):
    for pname in ("W1", "b1"):
        p = net_.params[pname]
        idxp = tuple(rng.integers(0, s) for s in p.shape)
        eps = 1e-6
        orig = p[idxp]
        p[idxp] = orig + eps
        lp = fprm_loss(model, feat, target, mflat, idx)
        p[idxp] = orig - eps
        lm = fprm_loss(model, feat, target, mflat, idx)
        p[idxp] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(gd_[pname][idxp])
        rel = abs(num - ana) / (abs(num) + abs(ana) + 1e-12)
        ok2 &= rel < 1e-4
        print(f"  {tag}.{pname:3s} 解析={ana:+.6f} 数值={num:+.6f} 相对误差={rel:.2e}")
print("  FPRM 梯度：", "通过" if ok2 else "不通过")

# ------------------------------------------------------- 频域损失梯度校验
model2 = DFCFPRM(window=W, latent=6, hidden=12, lam_dyn=0.0, seed=3,
                 scales=(4, 8), spec_nfreq=3)
f2 = model2._features(x, obs)
n2 = f2.shape[0]
model2._build(f2.shape[1], W * D)
m2 = model2._obs_in_window(obs)
t2 = embed_targets(x, W)
idx2 = np.arange(min(8, n2))


def spec_loss(model, feat, tgt, m, idx):
    zz = model.enc.forward(feat[idx])
    rr = model.dec.forward(zz).reshape(len(idx), W, D)
    S = model._spectrum(rr)
    Sref = model._spectrum(tgt[idx])
    vd = (m[idx].sum(axis=1) > 0).astype(float)
    sd = (S - Sref) * model.freq_w[None, :, None]
    den = max(float(np.sum(vd) * S.shape[1]), 1.0)
    return float(np.sum(sd * sd * vd[:, None, :]) / den)


rec2 = model2.dec.forward(model2.enc.forward(f2[idx2])).reshape(len(idx2), W, D)
S = model2._spectrum(rec2)
Sref = model2._spectrum(t2[idx2])
vd = (m2[idx2].sum(axis=1) > 0).astype(float)
sd = (S - Sref) * model2.freq_w[None, :, None]
den = max(float(np.sum(vd) * S.shape[1]), 1.0)
dS = 2.0 * sd * vd[:, None, :] / den
drec_spec = model2._spectrum_grad(dS)
print("\n频域损失有限差分校验（对 dec.W2 抽样）：")
p = model2.dec.params["W2"]
idxp = tuple(rng.integers(0, s) for s in p.shape)
eps = 1e-6
orig = p[idxp]
p[idxp] = orig + eps
lp = spec_loss(model2, f2, t2, m2, idx2)
p[idxp] = orig - eps
lm = spec_loss(model2, f2, t2, m2, idx2)
p[idxp] = orig
num = (lp - lm) / (2 * eps)
# 解析：dL/dW2 = A2^T @ drec_spec(flat)
model2.enc.forward(f2[idx2])
model2.dec.forward(model2.enc.forward(f2[idx2]))
ana_mat = model2.dec._cache["A2"].T @ drec_spec.reshape(len(idx2), -1)
ana = float(ana_mat[idxp])
rel = abs(num - ana) / (abs(num) + abs(ana) + 1e-12)
print(f"  解析={ana:+.6e} 数值={num:+.6e} 相对误差={rel:.2e}")
print("  频域梯度：", "通过" if rel < 1e-3 else "不通过")

# ------------------------------------------------------------------ 计时
print("\n训练/推断计时（T=3000, dim=20, rate=0.7, block）：")
from src import missing, systems  # noqa: E402
tr, _ = systems.generate_system("lorenz96", n_steps=3400, seed=7)
tr = tr[400:]
ktr = missing.make_missing(tr, "block", 0.7, seed=11)
ztr = np.nan_to_num(np.where(ktr, tr, 0.0), nan=0.0)
for cls in (FPRM, DFCFPRM):
    for hid, ep in ((128, 40),):
        m = cls(window=24, latent=48, hidden=hid, epochs=ep, batch=512, seed=0)
        t0 = time.perf_counter()
        m.fit(ztr, ktr)
        t1 = time.perf_counter()
        m.predict(ztr[:1000], ktr[:1000])
        t2 = time.perf_counter()
        print(f"  {cls.__name__:9s} hidden={hid} epochs={ep} "
              f"params={m.n_params:,} train={t1 - t0:.1f}s predict={t2 - t1:.2f}s")
