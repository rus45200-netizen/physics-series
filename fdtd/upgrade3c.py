#!/usr/bin/env python3
# upgrade3c.py — чистый протокол: PCA на train, спектральное отсечение пыли
# Запуск: cd ~/physics-series && python3 fdtd/upgrade3c.py
import numpy as np

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def ridge_fit(A, Y, lam=1e-1):
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])
    return np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y)

def ridge_pred(B, W):
    return np.hstack([B, np.ones((B.shape[0], 1))]) @ W

def energy(recs):
    en = np.abs(recs)
    bins = np.array_split(np.arange(recs.shape[2]), 8)
    return np.hstack([en[:, :, b].mean(axis=2) for b in bins])

def clean_split(flat_tr, flat_te, ncap, rel=1e-2):
    mu = flat_tr.mean(0)
    s, Vt = np.linalg.svd(flat_tr - mu, full_matrices=False)[1:]
    k = int((s > rel * s[0]).sum())
    if ncap: k = min(k, ncap)
    V = Vt[:k].T
    Ftr, Fte = (flat_tr - mu) @ V, (flat_te - mu) @ V
    muF, sdF = Ftr.mean(0), Ftr.std(0) + 1e-9
    return (Ftr - muF) / sdF, (Fte - muF) / sdF, k

for name in ["C", "E"]:
    d = np.load(f"upg2_{name}.npz")
    R0, R1, T2 = d["R0"], d["R1"], d["T2"]
    gain = (np.abs(R1).max(axis=2) / (np.abs(R0).max(axis=2) + 1e-12)).mean(1)
    flat = R0.reshape(200, -1)
    E = energy(R0)
    flat = np.hstack([flat, E])           # энергия — часть записи
    print(f"\n== {name}: чистый протокол, 10 сплитов ==")
    for ncap in [None, 24, 48]:
        rg, rt = [], []
        ks = []
        for seed in range(10):
            ii = np.random.default_rng(seed).permutation(200)
            tr, te = ii[:133], ii[133:]
            Atr, Ate, k = clean_split(flat[tr], flat[te], ncap)
            ks.append(k)
            rg.append(corr(ridge_pred(Ate, ridge_fit(Atr, gain[tr])), gain[te]))
            rt.append(corr(ridge_pred(Ate, ridge_fit(Atr, T2[tr])), T2[te]))
        tag = "все" if ncap is None else str(ncap)
        print(f"  cap={tag:>4s} (k={int(np.mean(ks)):3d}): "
              f"gain {np.mean(rg):.3f}±{np.std(rg):.3f}   "
              f"цель2 {np.mean(rt):.3f}±{np.std(rt):.3f}")
print("\n(спектральное отсечение убирает пыль; тут и только тут читаем финальные цифры ночи)")
