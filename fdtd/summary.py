#!/usr/bin/env python3
# summary.py — сводная таблица статьи: все конфигурации, один пайплайн
# (чистый PCA на train, 10-fold CV, ridge 1e-1) — тот же, что в upgrade7/fig1
import glob
import numpy as np

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def cv(F, Y, n_sp=10, lam=1e-1):
    NG = F.shape[0]; rs = []
    for seed in range(n_sp):
        ii = np.random.default_rng(seed).permutation(NG)
        tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        s, Vt = np.linalg.svd(F[tr] - mu, full_matrices=False)[1:]
        k = max(int((s > 1e-2 * s[0]).sum()), 1)
        Atr, Ate = (F[tr] - mu) @ Vt[:k].T, (F[te] - mu) @ Vt[:k].T
        muF, sdF = Atr.mean(0), Atr.std(0) + 1e-9
        A1 = np.hstack([(Atr - muF) / sdF, np.ones((Atr.shape[0], 1))])
        W = np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y[tr])
        B1 = np.hstack([(Ate - muF) / sdF, np.ones((Ate.shape[0], 1))])
        rs.append(corr(B1 @ W, Y[te]))
    return np.mean(rs), np.std(rs)

print(f"{'конфиг':<10s} {'N':>5s} {'признаков':>10s} {'corr(gain)':>12s} {'±':>6s}")
rows = []
for path in sorted(glob.glob("upg2_*.npz")):
    name = path.replace("upg2_", "").replace(".npz", "")
    try:
        d = np.load(path)
        R0, R1 = d["R0"], d["R1"]
    except Exception as e:
        print(f"{name:<10s} — пропуск: {e}")
        continue
    gain = (np.abs(R1).max(axis=2) / (np.abs(R0).max(axis=2) + 1e-12)).mean(1)
    F = R0.reshape(R0.shape[0], -1)
    m, s = cv(F, gain)
    rows.append((name, R0.shape[0], F.shape[1], m, s))
    print(f"{name:<10s} {R0.shape[0]:5d} {F.shape[1]:10d} {m:12.3f} {s:6.3f}")

print("\nбенчмарк геом-квадрат (E): 0.339")
print("хвост-30 (E, upgrade6):    0.491 / 0.500 (цель2), k=17")
with open("summary_table.md", "w") as f:
    f.write("| конфиг | N | признаков | corr(gain) | ± |\n|---|---|---|---|---|\n")
    for n, ng, nf, m, s in rows:
        f.write(f"| {n} | {ng} | {nf} | {m:.3f} | {s:.3f} |\n")
print("сохранено: summary_table.md")
