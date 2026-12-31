#!/usr/bin/env python3
# upgrade8.py — №83: две реализации cv расходятся (0.526 vs 0.597)
import numpy as np

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def ridge_fit(A, Y, lam=1e-1):
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])
    return np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y)

d = np.load("upg2_E.npz")
R0, R1 = d["R0"], d["R1"]
gain = (np.abs(R1).max(axis=2) / (np.abs(R0).max(axis=2) + 1e-12)).mean(1)
F = R0.reshape(R0.shape[0], -1)
NG = F.shape[0]

def cv_v1(F, Y, seed):
    ii = np.random.default_rng(seed).permutation(NG)
    tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
    s, Vt = np.linalg.svd(F[tr] - mu, full_matrices=False)[1:]
    k = max(int((s > 1e-2 * s[0]).sum()), 1)
    V = Vt[:k].T
    Atr, Ate = (F[tr] - mu) @ V, (F[te] - mu) @ V
    muF, sdF = Atr.mean(0), Atr.std(0) + 1e-9
    W = ridge_fit((Atr - muF) / sdF, Y[tr])
    return corr(np.hstack([(Ate - muF) / sdF, np.ones((Ate.shape[0], 1))]) @ W, Y[te])

def cv_v2(F, Y, seed):
    ii = np.random.default_rng(seed).permutation(NG)
    tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
    mu = F[tr].mean(0)
    s, Vt = np.linalg.svd(F[tr] - mu, full_matrices=False)[1:]
    k = max(int((s > 1e-2 * s[0]).sum()), 1)
    V = Vt[:k].T
    Atr, Ate = (F[tr] - mu) @ V, (F[te] - mu) @ V
    muF, sdF = Atr.mean(0), Atr.std(0) + 1e-9
    W = ridge_fit((Atr - muF) / sdF, Y[tr])
    return corr(np.hstack([(Ate - muF) / sdF, np.ones((Ate.shape[0], 1))]) @ W, Y[te])

print(f"{'сплит':>5s} | {'v1(fig1)':>8s} {'v2(upg7)':>8s} {'Delta':>10s}")
for seed in range(10):
    r1, r2 = cv_v1(F, gain, seed), cv_v2(F, gain, seed)
    flag = "  <-- РАСХОЖДЕНИЕ" if abs(r1 - r2) > 1e-9 else ""
    print(f"{seed:5d} | {r1:8.4f} {r2:8.4f} {r1-r2:10.2e}{flag}")
