"""冒烟测试：验证复现现象是否与论文一致。

预期：β 增大→相对熵 s 下降（更茧房）；|γ-| 增大→s 上升（更多样）；
     σ 增大→s 上升（更多样）；γ+ 增大→s 下降。
"""
import sys
sys.path.insert(0, ".")
from src.model import AdaptiveInfoModel

def avg_s(beta=4.0, gp=1.0, gn=-0.3, sig=0.04, users=100, steps=400, seed=0):
    m = AdaptiveInfoModel(n_users=users, beta=beta, gamma_pos=gp,
                          gamma_neg=gn, sigma=sig, seed=seed)
    s, _ = m.run(n_steps=steps)
    return s[-20:].mean()   # 收敛后平均

print("=== β 扫描 (gp=1,gn=-0.3,sig=0.04) ===")
for b in [0, 2, 4, 7, 10]:
    print(f"  β={b:2d}: s={avg_s(beta=b):.4f}")

print("=== |γ-| 扫描 (β=4, gp=1, sig=0.04) ===")
for gn in [-0.1, -0.3, -0.6, -0.9]:
    print(f"  γ-={gn:+.2f}: s={avg_s(gn=gn):.4f}")

print("=== σ 扫描 (β=4, gp=1, gn=-0.3) ===")
for sig in [0.01, 0.04, 0.08, 0.16]:
    print(f"  σ={sig:.2f}: s={avg_s(sig=sig):.4f}")

print("=== γ+ 扫描 (β=4, gn=-0.3, sig=0.04) ===")
for gp in [0.1, 0.5, 1.0, 2.0]:
    print(f"  γ+={gp:.1f}: s={avg_s(gp=gp):.4f}")
