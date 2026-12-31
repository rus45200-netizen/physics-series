#!/usr/bin/env python3
# upgrade3.py — свип компонент до 160 + проверка на переобучение (самодостаточный)
# Запуск: python3 upgrade3.py   (требует upg2_B/C/E.npz от upgrade2.py)
import os
import numpy as np

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def ridge_fit(A, Y, lam=1e-2):
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])
    return np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y)

def ridge_pred(B, W):
    return np.hstack([B, np.ones((B.shape[0], 1))]) @ W

def lin_feats(flat, ncomp):
    mu = flat.mean(0)
    V = np.linalg.svd(flat - mu, full_matrices=False)[2][:ncomp].T
    return (flat - mu) @ V

def energy_feats(recs, ncomp=10):
    en = np.abs(recs)
    bins = np.array_split(np.arange(recs.shape[2]), 8)
    E = np.hstack([en[:, :, b].mean(axis=2) for b in bins])
    muE = E.mean(0)
    VE = np.linalg.svd(E - muE, full_matrices=False)[2][:ncomp].T
    return (E - muE) @ VE

def cv_corr(F, Y, n_sp=10):
    NG = F.shape[0]
    rs = []
    for seed in range(n_sp):
        ii = np.random.default_rng(seed).permutation(NG)
        tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        rs.append(corr(ridge_pred((F[te] - mu) / sd,
                                  ridge_fit((F[tr] - mu) / sd, Y[tr])), Y[te]))
    return float(np.mean(rs))

data, gains, T2s = {}, {}, {}
for name in ["B", "C", "E"]:
    d = np.load(f"upg2_{name}.npz")
    R0, R1, T2 = d["R0"], d["R1"], d["T2"]
    data[name] = (R0, R1, T2)
    gains[name] = (np.abs(R1).max(axis=2) / (np.abs(R0).max(axis=2) + 1e-12)).mean(1)
    T2s[name] = T2

print("== свип ncomp: 64/96/128/160, 10 сплитов, конфиги C и E ==")
print(f"{'ncomp':>6s} {'C:цель2':>10s} {'E:цель2':>10s} {'E:gain':>8s}")
for nc in [64, 96, 128, 160]:
    row = [f"{nc:6d}"]
    R0c, R1c, T2c = data["C"]
    Fc = lin_feats(R0c.reshape(200, -1), nc)
    row.append(f"{cv_corr(Fc, T2s['C']):10.3f}")
    R0e, R1e, T2e = data["E"]
    FE = np.hstack([lin_feats(R0e.reshape(200, -1), nc), energy_feats(R0e)])
    row.append(f"{cv_corr(FE, T2s['E']):10.3f}")
    row.append(f"{cv_corr(FE, gains['E']):8.3f}")
    print(" ".join(row))
print("(если цифры держатся на 128-160 — плато честное, горлышко было в 96)")
