#!/usr/bin/env python3
# upgrade4.py — контроль: геометрия против записи против их суммы + перестановочный тест
# Запуск: cd ~/physics-series && python3 fdtd/upgrade4.py
import numpy as np

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def ridge_fit(A, Y, lam=1e-1):
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])
    return np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y)

def ridge_pred(B, W):
    return np.hstack([B, np.ones((B.shape[0], 1))]) @ W

def cv(F, Y, n_sp=10):
    NG = F.shape[0]; rs = []
    for seed in range(n_sp):
        ii = np.random.default_rng(seed).permutation(NG)
        tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        rs.append(corr(ridge_pred((F[te]-mu)/sd, ridge_fit((F[tr]-mu)/sd, Y[tr])), Y[te]))
    return float(np.mean(rs))

rng = np.random.default_rng(42)
G = np.column_stack([rng.uniform(0.8, 2.4, 200), rng.uniform(0.8, 2.4, 200),
                     rng.uniform(0.6, 1.8, 200), rng.uniform(-8, 8, 200)])

def rec_feats(flat):
    mu = flat.mean(0)
    s, Vt = np.linalg.svd(flat - mu, full_matrices=False)[1:]
    k = int((s > 1e-2 * s[0]).sum())
    V = Vt[:k].T
    Fq = (flat - mu) @ V
    muF, sdF = Fq.mean(0), Fq.std(0) + 1e-9
    return (Fq - muF) / sdF, k

datasets = {}
d = np.load("feed2_recs.npz")
R0, R1, T2 = d["R0"], d["R1"], d["T2"]
gain = (np.abs(R1).max(axis=2) / (np.abs(R0).max(axis=2) + 1e-12)).mean(1)
Fq, k = rec_feats(R0.reshape(200, -1))
datasets["feed"] = (Fq, gain, T2, k)

for name in ["C", "E"]:
    d = np.load(f"upg2_{name}.npz")
    R0, R1, T2 = d["R0"], d["R1"], d["T2"]
    gain = (np.abs(R1).max(axis=2) / (np.abs(R0).max(axis=2) + 1e-12)).mean(1)
    Fq, k = rec_feats(R0.reshape(200, -1))
    datasets[name] = (Fq, gain, T2, k)

print(f"{'данные':6s} {'k':>4s} | {'gain: геом':>10s} {'запись':>7s} {'обе':>7s} "
      f"| {'цель2: геом':>10s} {'запись':>7s} {'обе':>7s}")
for name, (Fq, gain, T2, k) in datasets.items():
    Fg = (G - G.mean(0)) / (G.std(0) + 1e-9)
    Fb = np.hstack([Fg, Fq])
    print(f"{name:6s} {k:4d} | {cv(Fg, gain):10.3f} {cv(Fq, gain):7.3f} {cv(Fb, gain):7.3f} "
          f"| {cv(Fg, T2):10.3f} {cv(Fq, T2):7.3f} {cv(Fb, T2):7.3f}")

print("\n== перестановочный тест (шумовой пол) ==")
rs = np.random.default_rng(7)
Fq, gain, T2, k = datasets["feed"]
sh = rs.permutation(gain)
print(f"  feed, gain перемешан: corr = {cv(Fq, sh):.3f}  (должно быть ~0)")
print("(если 'геом' ~ 0.99 на feed — куб не добавляет ничего; если запись заметно выше — она несёт лишнее)")
