#!/usr/bin/env python3
# upgrade7.py — закрытие №81: разложение разницы 0.551 vs 0.652 по факторам
# A: PCA на всех данных + 10 сплитов (рецепт upgrade4)
# B: чистый PCA на train + 10 сплитов
# C: чистый PCA на train + 5 сплитов (рецепт upgrade5, 48/240)
# Запуск: cd ~/physics-series && python3 fdtd/upgrade7.py   (~секунды)
import numpy as np

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def ridge_fit(A, Y, lam=1e-1):
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])
    return np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y)

def ridge_pred(B, W):
    return np.hstack([B, np.ones((B.shape[0], 1))]) @ W

def split_idx(NG, seed):
    ii = np.random.default_rng(seed).permutation(NG)
    return ii[:NG * 2 // 3], ii[NG * 2 // 3:]

def run(F, Y, n_sp, clean_pca):
    NG = F.shape[0]; rs = []
    for seed in range(n_sp):
        tr, te = split_idx(NG, seed)
        if clean_pca:
            mu = F[tr].mean(0)
            s, Vt = np.linalg.svd(F[tr] - mu, full_matrices=False)[1:]
            k = max(int((s > 1e-2 * s[0]).sum()), 1)
            V = Vt[:k].T
        else:
            mu = F.mean(0)                       # утечка: PCA на всех данных
            s, Vt = np.linalg.svd(F - mu, full_matrices=False)[1:]
            k = max(int((s > 1e-2 * s[0]).sum()), 1)
            V = Vt[:k].T
        Atr, Ate = (F[tr] - mu) @ V, (F[te] - mu) @ V
        muF, sdF = Atr.mean(0), Atr.std(0) + 1e-9
        rs.append(corr(ridge_pred((Ate - muF) / sdF,
                                  ridge_fit((Atr - muF) / sdF, Y[tr])), Y[te]))
    return np.mean(rs), np.std(rs), rs

d = np.load("upg2_E.npz")
R0, R1, T2 = d["R0"], d["R1"], d["T2"]
gain = (np.abs(R1).max(axis=2) / (np.abs(R0).max(axis=2) + 1e-12)).mean(1)
F = R0.reshape(R0.shape[0], -1)

print(f"фичи: {F.shape[1]} чисел, E-конфиг, полная запись")
for name, n_sp, cl in [("A: PCA-на-всех, 10 сплитов", 10, False),
                       ("B: чистый PCA,     10 сплитов", 10, True),
                       ("C: чистый PCA,      5 сплитов",  5, True)]:
    m, s, rs = run(F, gain, n_sp, cl)
    print(f"  {name}: gain {m:.3f} ± {s:.3f}   сплиты: {[round(r,2) for r in rs]}")
print("(если B ~ C — дело в разбросе сплитов; если A существенно"
      " отлична от B — утечка PCA тоже вносит вклад)")
