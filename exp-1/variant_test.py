"""变体对比：低秩基解码器 vs 直接全窗口解码器。

用于判定 FPRM 收敛困难是否来自"用少数平滑 DCT 模态参数化窗口"这一约束。
"""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, ".")

from src import metrics, missing, systems  # noqa: E402
from src.fprm import FPRM, MLP  # noqa: E402
from src.utils import Adam, Standardizer, Timer  # noqa: E402


class DirectFPRM(FPRM):
    """解码器直接输出整个窗口 (W*D)，不做低秩基约束；推断时复制观测位。"""

    name = "Direct-FPRM (直接解码)"

    def __init__(self, *a, **kw):
        kw.pop("n_modes", None)
        super().__init__(*a, n_modes=2, **kw)
        self.basis = np.zeros((1, self.window))     # 占位，不使用

    def _build(self, n_in: int, d: int) -> None:
        rng = np.random.default_rng(self.seed)
        self.n_dim = int(d)
        self.enc = MLP(n_in, self.hidden, self.latent, rng, n_layers=2)
        self.dec = MLP(self.latent, self.hidden, self.window * d, rng,
                       n_layers=2, last_gain=0.3, zero_last=True)
        self.dyn = MLP(self.latent, self.hidden // 2, self.latent, rng,
                       n_layers=1, last_gain=0.2)
        self.Wskip, self.bskip = init = (None, None)
        params = {}
        for tag, net_ in (("e", self.enc), ("d", self.dec), ("y", self.dyn)):
            for k, v in net_.params.items():
                params[f"{tag}{k}"] = v
        self._params = params
        self.n_params = int(sum(v.size for v in params.values()))
        self.opt = Adam(params, lr=self.lr, weight_decay=1e-6, clip=5.0)

    @property
    def n_basis(self) -> int:
        return 1

    @property
    def n_coeff_dim(self) -> int:
        return self.window

    def _decode_coeffs(self, feat):
        z = self.enc.forward(feat)
        c = self.dec.forward(z)
        return c.reshape(len(feat), self.window, self.n_dim)

    def _window_signal_twd(self, rec):
        return rec

    def _state_at_end(self, coeffs):
        return coeffs[:, -1, :]

    def _step(self, feat, maskv, target_win, b, stat, n):
        m = maskv[b]
        z = self.enc.forward(feat[b])
        rec = self.dec.forward(z).reshape(len(b), self.window, self.n_dim)
        tgt = target_win[b]
        mf = m.astype(np.float64)
        diff = (rec - tgt) * mf
        denom = max(float(mf.sum()), 1.0)
        loss_rec = float(np.sum(diff * diff) / denom)
        drec = 2.0 * diff / denom
        parts = {"d": self.dec.backward(drec.reshape(len(b), -1))}
        dz = self.dec.input_grad(drec.reshape(len(b), -1))
        loss_dyn = 0.0
        half = b[: max(64, len(b) // 2)]
        nb1 = half[half + 1 < n]
        if self.lam_dyn > 0 and nb1.size > 0:
            z2 = self.enc.forward(feat[nb1 + 1])
            rank = np.empty(n, dtype=np.int64)
            rank[b] = np.arange(b.size)
            pos = rank[nb1]
            znext = self.dyn.forward(z[pos])
            dd = znext - z2
            scale = float(np.mean(np.abs(z2))) + 1e-6
            loss_dyn = float(np.mean(dd * dd) / scale ** 2)
            dzn = 2.0 * dd / (dd.size * scale ** 2)
            parts["y"] = self.dyn.backward(dzn)
            dz = dz.copy()
            dz[pos] += self.dyn.input_grad(dzn)
            self.enc.forward(feat[b])
            parts["e"] = self.enc.backward(dz)
        else:
            parts["e"] = self.enc.backward(dz)
        self.opt.step(self._pack(parts))
        stat["rec"] += loss_rec
        stat["aux"] += 0.0
        stat["dyn"] += loss_dyn
        stat["nb"] += 1

    def _extra_loss(self, coeffs, m, tgt):
        return 0.0, 0.0


def main():
    rate = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 150
    traj, _ = systems.generate_system("lorenz96", n_steps=1800 + 800 + 500, seed=7)
    traj = traj[500:]
    train, test = traj[:1800], traj[1800:2600]
    ktr = missing.make_missing(train, "point", rate, seed=100)
    kte = missing.make_missing(test, "point", rate, seed=5100)
    xo_tr = missing.apply_missing(train, ktr)
    xo_te = missing.apply_missing(test, kte)
    std = Standardizer().fit(xo_tr, ktr)
    z_tr = std.transform(np.nan_to_num(xo_tr, nan=0.0))
    z_te = std.transform(np.nan_to_num(xo_te, nan=0.0))
    for cls in (FPRM, DirectFPRM):
        m = cls(window=24, latent=64, hidden=256, epochs=epochs, batch=256,
                lr=3e-3, seed=0)
        t0 = time.time()
        m.fit(z_tr, ktr)
        t1 = time.time()
        p = std.inverse(m.predict(z_te, kte))
        ev = metrics.evaluate(test, p, kte)
        print(f"  {cls.name:22s} loss末={m.history[-1]['loss_rec']:.5f} "
              f"M_RMSE={ev['M_RMSE']:.4f} M_Corr={ev['M_Corr']:.4f} "
              f"({t1 - t0:.1f}s)")
    from src import baselines  # noqa: E402
    lin, _ = baselines.run_baseline("linear", xo_te)
    print(f"  {'线性插值':22s} M_RMSE="
          f"{metrics.evaluate(test, lin, kte)['M_RMSE']:.4f}")


if __name__ == "__main__":
    main()
