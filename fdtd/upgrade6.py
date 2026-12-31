#!/usr/bin/env python3
# upgrade6.py — что несёт хвост? Окна по времени из записи 2 слушателей
# Гипотеза (из upgrade5): поздние шаги = резонансные моды = код высокого Q
# Запуск: cd ~/physics-series && python3 fdtd/upgrade6.py   (~секунды, кэш E)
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
        A = F[tr]; mu, sd = A.mean(0), A.std(0) + 1e-9
        s, Vt = np.linalg.svd(A - mu, full_matrices=False)[1:]
        k = max(int((s > 1e-2 * s[0]).sum()), 1)
        V = Vt[:k].T
        Atr, Ate = (F[tr] - mu) @ V, (F[te] - mu) @ V
        muF, sdF = Atr.mean(0), Atr.std(0) + 1e-9
        rs.append(corr(ridge_pred((Ate - muF) / sdF,
                                  ridge_fit((Atr - muF) / sdF, Y[tr])), Y[te]))
    return float(np.mean(rs))

d = np.load("upg2_E.npz")
R0, R1, T2 = d["R0"], d["R1"], d["T2"]
gain = (np.abs(R1).max(axis=2) / (np.abs(R0).max(axis=2) + 1e-12)).mean(1)
sel = np.array([0, 47])                       # те же 2 уха, что били в upgrade5
T = R0.shape[2]                               # 240

def feats(t0, t1):
    Fq = R0[:, sel, t0:t1].reshape(200, -1)
    mu = Fq.mean(0)
    s, Vt = np.linalg.svd(Fq - mu, full_matrices=False)[1:]
    k = max(int((s > 1e-2 * s[0]).sum()), 1)
    Fz = (Fq - mu) @ Vt[:k].T
    muF, sdF = Fz.mean(0), Fz.std(0) + 1e-9
    return (Fz - muF) / sdF, k

W = 60
print("== скользящее окно W=60 по времени (2 слушателя) ==")
print(f"{'окно':>10s} | {'gain':>6s} {'цель2':>6s}   k")
for t0 in range(0, T, W):
    Fz, k = feats(t0, t0 + W)
    print(f"[{t0:3d},{t0+W:3d}) | {cv(Fz, gain):6.3f} {cv(Fz, T2):6.3f}   {k}")

print("\n== наращиваемый старт записи (0..T_end) ==")
print(f"{'до':>4s} | {'gain':>6s} {'цель2':>6s}   k")
for te_ in [30, 60, 90, 120, 160, 200, 240]:
    Fz, k = feats(0, te_)
    print(f"{te_:4d} | {cv(Fz, gain):6.3f} {cv(Fz, T2):6.3f}   {k}")

print("\n== хвост отдельно (последние N шагов) ==")
print(f"{'хвост':>6s} | {'gain':>6s} {'цель2':>6s}   k")
for n in [30, 60, 120]:
    Fz, k = feats(T - n, T)
    print(f"{n:6d} | {cv(Fz, gain):6.3f} {cv(Fz, T2):6.3f}   {k}")

print("\n(если поздние окна > ранних — гипотеза мод подтверждена;")
print(" если gain насквозь растёт от старта — растёт просто объём информации)")
