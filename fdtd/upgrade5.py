#!/usr/bin/env python3
# upgrade5.py — кривая стоимости линеаризации: corr vs (число слушателей, длина записи)
# Плюс бенчмарк: квадратичная модель по геометрии — запись должна её превосходить.
# Запуск: cd ~/physics-series && python3 fdtd/upgrade5.py   (~2-4 мин на телефоне)
import numpy as np

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def ridge_fit(A, Y, lam=1e-1):
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])
    return np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y)

def ridge_pred(B, W):
    return np.hstack([B, np.ones((B.shape[0], 1))]) @ W

def cv(F, Y, n_sp=5):
    NG = F.shape[0]; rs = []
    for seed in range(n_sp):
        ii = np.random.default_rng(seed).permutation(NG)
        tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
        A = F[tr]; mu, sd = A.mean(0), A.std(0) + 1e-9
        s, Vt = np.linalg.svd(A - mu, full_matrices=False)[1:]
        k = int((s > 1e-2 * s[0]).sum())
        V = Vt[:k].T
        Atr, Ate = (F[tr] - mu) @ V, (F[te] - mu) @ V
        muF, sdF = Atr.mean(0), Atr.std(0) + 1e-9
        rs.append(corr(ridge_pred((Ate - muF) / sdF,
                                  ridge_fit((Atr - muF) / sdF, Y[tr])), Y[te]))
    return float(np.mean(rs))

def quad_feats(G):
    g = (G - G.mean(0)) / (G.std(0) + 1e-9)
    cols = [g] + [(g[:, i] * g[:, j]).reshape(-1, 1) for i in range(4) for j in range(i, 4)]
    return np.hstack(cols)

rng = np.random.default_rng(42)
G = np.column_stack([rng.uniform(0.8, 2.4, 200), rng.uniform(0.8, 2.4, 200),
                     rng.uniform(0.6, 1.8, 200), rng.uniform(-8, 8, 200)])
Gq = quad_feats(G)

d = np.load("upg2_E.npz")
R0, R1, T2 = d["R0"], d["R1"], d["T2"]
gain = (np.abs(R1).max(axis=2) / (np.abs(R0).max(axis=2) + 1e-12)).mean(1)

idx48 = np.linspace(8, 52, 48).round().astype(int)
print("== кривая стоимости: corr(gain) | corr(цель2) по (слушатели, T) ==")
print(f"{'n_obs':>5s} {'T':>4s} | {'gain':>6s} {'цель2':>6s}")
for n_obs in [2, 6, 12, 24, 48]:
    sel = np.linspace(0, 47, n_obs).round().astype(int)
    for T in [60, 120, 240]:
        Fq = R0[np.ix_(range(200), sel, range(T))].reshape(200, -1)
        mu = Fq.mean(0)
        s, Vt = np.linalg.svd(Fq - mu, full_matrices=False)[1:]
        k = int((s > 1e-2 * s[0]).sum())
        V = Vt[:k].T
        Fz = (Fq - mu) @ V
        muF, sdF = Fz.mean(0), Fz.std(0) + 1e-9
        Fz = (Fz - muF) / sdF
        print(f"{n_obs:5d} {T:4d} | {cv(Fz, gain):6.3f} {cv(Fz, T2):6.3f}   (k={k})")

print("\n== бенчмарк: квадратичная модель по геометрии (14 признаков) ==")
print(f"  геом-квадрат: corr(gain) = {cv(Gq, gain):.3f}   corr(цель2) = {cv(Gq, T2):.3f}")
print("(запись должна бить квадратичную модель — иначе куб не нужен)")
