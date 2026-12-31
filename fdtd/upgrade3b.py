#!/usr/bin/env python3
# upgrade3b.py — спектр записи, эффективный ранг, по-сплитная corr без утечки
# Запуск: cd ~/physics-series && python3 fdtd/upgrade3b.py
import numpy as np

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def ridge_fit(A, Y, lam=1e-2):
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])
    return np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y)

def ridge_pred(B, W):
    return np.hstack([B, np.ones((B.shape[0], 1))]) @ W

d = np.load("upg2_C.npz")
R0, T2 = d["R0"], d["T2"]
flat = R0.reshape(200, -1)
X = flat - flat.mean(0)

print("== спектр сингулярных чисел записи C ==")
s = np.linalg.svd(X, compute_uv=False)
tot = (s ** 2).sum()
print(f"s[0..3]:   {np.round(s[:4], 4)}")
print(f"s[60..70]: {np.round(s[60:70], 8)}")
print(f"s[90..104]: {np.round(s[90:104], 10)}")
rank95 = int(np.searchsorted(np.cumsum(s ** 2) / tot, 0.95) + 1)
rank99 = int(np.searchsorted(np.cumsum(s ** 2) / tot, 0.99) + 1)
print(f"компонент на 95% дисперсии: {rank95}, на 99%: {rank99}")

print("\n== по-сплитная corr(цель2), PCA фитится ТОЛЬКО на train ==")
print(f"{'seed':>4s} " + " ".join(f"nc={nc:<5d}" for nc in [48, 64, 80, 96, 128]))
for seed in range(10):
    ii = np.random.default_rng(seed).permutation(200)
    tr, te = ii[:133], ii[133:]
    vals = []
    for nc in [48, 64, 80, 96, 128]:
        mu_tr = flat[tr].mean(0)
        Vt = np.linalg.svd(flat[tr] - mu_tr, full_matrices=False)[2]
        V = Vt[:min(nc, len(tr) - 1)].T          # не больше, чем train-1
        Ftr, Fte = (flat[tr] - mu_tr) @ V, (flat[te] - mu_tr) @ V
        mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-9
        Atrz, Atez = (Ftr - mu) / sd, (Fte - mu) / sd
        vals.append(corr(ridge_pred(Atez, ridge_fit(Atrz, T2[tr])), T2[te]))
    print(f"{seed:4d} " + " ".join(f"{v:7.3f}" for v in vals))
print("(сравни столбцы: где валится 64 и держится ли 96-128 по каждому сплиту)")
