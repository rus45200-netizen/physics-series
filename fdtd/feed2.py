#!/usr/bin/env python3
# feed2.py — feed-конфиг (12 слушателей, T=180) через чистый протокол.
# Проверка: сколько от 0.99 (и от 8.3 сигмы) выживает без утечки.
# Запуск: cd ~/physics-series && python3 fdtd/feed2.py
import os
import numpy as np

C, T, NG = 0.5, 180, 200

def make_eps(N, w1, w2, g, dy):
    eps = np.ones((N, N)); cy = N // 2
    c2 = cy + int(round(dy))
    g_lo, g_hi = c2 - int(round(g / 2)), c2 + int(round(g / 2))
    slits = [(g_hi, g_hi + int(round(w1))), (g_lo - int(round(w2)), g_lo)]
    for i in (28, 29):
        eps[i, :] = 6.0
        for lo, hi in slits:
            eps[i, max(0, lo):min(N, hi)] = 1.0
    return eps

def sponge_mask(N, width, smax):
    m = np.ones((N, N)); ramp = np.linspace(0, smax, width)
    for k in range(width):
        v = 1.0 - ramp[k]
        m[k, :] *= v; m[N-1-k, :] *= v; m[:, k] *= v; m[:, N-1-k] *= v
    return m

def run_fdtd(geom, kerr):
    N = 61
    eps0 = make_eps(N, *geom); mask = sponge_mask(N, 8, 0.15)
    Ez = np.zeros((N, N)); Hx = np.zeros((N, N)); Hy = np.zeros((N, N))
    cy = N // 2; ys = np.arange(N)
    obs_x = np.linspace(8, 52, 12).round().astype(int)
    rec = np.zeros((12, T)); fmax_in = 0.0
    for t in range(T):
        src = np.exp(-((t - 20) / 6.0) ** 2)
        Ez[10, :] += src * np.exp(-((ys - cy) / 10.0) ** 2)
        Hx[:, :-1] += -C * (Ez[:, 1:] - Ez[:, :-1])
        Hy[:-1, :] +=  C * (Ez[1:, :] - Ez[:-1, :])
        dHy = np.zeros_like(Ez); dHy[1:, :] = Hy[1:, :] - Hy[:-1, :]
        dHx = np.zeros_like(Ez); dHx[:, 1:] = Hx[:, 1:] - Hx[:, :-1]
        curl = dHy - dHx
        eps_eff = eps0 * (1.0 + kerr * Ez ** 2) if kerr > 0 else eps0
        Ez[1:-1, 1:-1] += (C / eps_eff[1:-1, 1:-1]) * curl[1:-1, 1:-1]
        Ez *= mask; Hx *= mask; Hy *= mask
        rec[:, t] = Ez[52, obs_x]
        if kerr > 0 and t >= 100:
            fmax_in = max(fmax_in, float(np.abs(Ez[18:34, 20:42]).max()))
    return rec, fmax_in

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def ridge_fit(A, Y, lam=1e-1):
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])
    return np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y)

def ridge_pred(B, W):
    return np.hstack([B, np.ones((B.shape[0], 1))]) @ W

def clean_split(tr, te, rel=1e-2):
    mu = tr.mean(0)
    s, Vt = np.linalg.svd(tr - mu, full_matrices=False)[1:]
    k = int((s > rel * s[0]).sum())
    V = Vt[:k].T
    Ftr, Fte = (tr - mu) @ V, (te - mu) @ V
    muF, sdF = Ftr.mean(0), Ftr.std(0) + 1e-9
    return (Ftr - muF) / sdF, (Fte - muF) / sdF, k

F = "feed2_recs.npz"
if os.path.exists(F):
    d = np.load(F); R0, R1, T2 = d["R0"], d["R1"], d["T2"]
else:
    R0 = np.zeros((NG, 12, T)); R1 = np.zeros_like(R0); T2 = np.zeros(NG)
    rng = np.random.default_rng(42)
    G = np.column_stack([rng.uniform(0.8, 2.4, NG), rng.uniform(0.8, 2.4, NG),
                         rng.uniform(0.6, 1.8, NG), rng.uniform(-8, 8, NG)])
    for i, gm in enumerate(G):
        R0[i], _ = run_fdtd(tuple(gm), 0.0)
        R1[i], fm = run_fdtd(tuple(gm), 100.0)
        T2[i] = fm
    np.savez_compressed(F, R0=R0, R1=R1, T2=T2)

gain = (np.abs(R1).max(axis=2) / (np.abs(R0).max(axis=2) + 1e-12)).mean(1)
flat = R0.reshape(NG, -1)

rg, rt, ks = [], [], []
for seed in range(10):
    ii = np.random.default_rng(seed).permutation(NG)
    tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
    Atr, Ate, k = clean_split(flat[tr], flat[te])
    ks.append(k)
    rg.append(corr(ridge_pred(Ate, ridge_fit(Atr, gain[tr])), gain[te]))
    rt.append(corr(ridge_pred(Ate, ridge_fit(Atr, T2[tr])), T2[te]))
print(f"feed-конфиг (12 слушателей, T={T}), чистый протокол, 10 сплитов")
print(f"  k (каналов записи): {np.mean(ks):.1f}")
print(f"  corr(gain):  {np.mean(rg):.3f} ± {np.std(rg):.3f}   <- было 0.99 с утечкой")
print(f"  corr(цель2): {np.mean(rt):.3f} ± {np.std(rt):.3f}")
print("(если ~0.5-0.6 — утёкшая цифра 0.99 подтверждена как самозванец окончательно)")
