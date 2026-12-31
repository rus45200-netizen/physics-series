#!/usr/bin/env python3
# fig1.py — рисунок 1 статьи: (а) кривая стоимости, (б) анатомия хвоста
# Всё из кэшей upg2_E.npz, без физики. Запуск: python3 fdtd/fig1.py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def cv(F, Y, n_sp=10):
    NG = F.shape[0]; rs = []
    for seed in range(n_sp):
        ii = np.random.default_rng(seed).permutation(NG)
        tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        s, Vt = np.linalg.svd(F[tr] - mu, full_matrices=False)[1:]
        k = max(int((s > 1e-2 * s[0]).sum()), 1)
        V = Vt[:k].T
        Atr, Ate = (F[tr] - mu) @ V, (F[te] - mu) @ V
        muF, sdF = Atr.mean(0), Atr.std(0) + 1e-9
        A1 = np.hstack([(Atr - muF) / sdF, np.ones((Atr.shape[0], 1))])
        W = np.linalg.solve(A1.T @ A1 + 1e-1 * np.eye(A1.shape[1]), A1.T @ Y[tr])
        B1 = np.hstack([(Ate - muF) / sdF, np.ones((Ate.shape[0], 1))])
        rs.append(corr(B1 @ W, Y[te]))
    return float(np.mean(rs))

d = np.load("upg2_E.npz")
R0, R1, T2 = d["R0"], d["R1"], d["T2"]
gain = (np.abs(R1).max(axis=2) / (np.abs(R0).max(axis=2) + 1e-12)).mean(1)
Ffull = R0.reshape(200, -1)
honest = cv(Ffull, gain)

# (а) кривая стоимости
grid = []
for n_obs in [2, 6, 12, 24, 48]:
    sel = np.linspace(0, 47, n_obs).round().astype(int)
    row = []
    for T in [60, 120, 240]:
        Fq = R0[np.ix_(range(200), sel, range(T))].reshape(200, -1)
        mu = Fq.mean(0)
        s, Vt = np.linalg.svd(Fq - mu, full_matrices=False)[1:]
        k = max(int((s > 1e-2 * s[0]).sum()), 1)
        V = Vt[:k].T
        Fz = (Fq - mu) @ V
        row.append(cv((Fz - Fz.mean(0)) / (Fz.std(0) + 1e-9), gain))
    grid.append(row)
grid = np.array(grid)

# (б) скользящее окно W=60, 2 слушателя
sel2 = [0, 47]; W = 60; T = R0.shape[2]
windows, wgain = [], []
for t0 in range(0, T, W):
    Fq = R0[:, sel2, t0:t0 + W].reshape(200, -1)
    mu = Fq.mean(0)
    s, Vt = np.linalg.svd(Fq - mu, full_matrices=False)[1:]
    k = max(int((s > 1e-2 * s[0]).sum()), 1)
    Fz = (Fq - mu) @ Vt[:k].T
    windows.append(t0); wgain.append(cv((Fz - Fz.mean(0)) / (Fz.std(0) + 1e-9), gain))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
for row, T in zip(range(3), [60, 120, 240]):
    ax1.plot([2, 6, 12, 24, 48], grid[:, row], "o-", label=f"T={T}")
ax1.axhline(0.339, color="gray", ls="--", lw=1, label="геом-квадрат (бенчмарк)")
ax1.axhline(honest, color="red", ls=":", lw=1.5, label=f"полная запись ({honest:.2f})")
ax1.set_xlabel("число слушателей"); ax1.set_ylabel("corr(gain)")
ax1.set_title("(а) стоимость линеаризации"); ax1.legend(fontsize=8); ax1.set_ylim(-0.2, 1.0)
ax2.plot(np.array(windows) + W / 2, wgain, "o-")
ax2.set_xlabel("центр окна, шаг FDTD"); ax2.set_ylabel("corr(gain)")
ax2.set_title("(б) анатомия хвоста (2 слушателя, окно 60)")
fig.tight_layout()
fig.savefig("figs/fig_cost_and_tail.png", dpi=150)
print("сохранено: figs/fig_cost_and_tail.png, честная оценка =", round(honest, 3))
