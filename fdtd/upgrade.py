#!/usr/bin/env python3
# upgrade.py — три рычага: слушатели, Q, нелинейное чтение. Тест на трудной цели.
# Запуск: python3 upgrade.py [quick]
import sys, os, time
import numpy as np

N_GRID, C, T = 61, 0.5, 240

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

def run_fdtd(geom, kerr, n_obs, sp_w, smax):
    N = N_GRID
    eps0 = make_eps(N, *geom); mask = sponge_mask(N, sp_w, smax)
    Ez = np.zeros((N, N)); Hx = np.zeros((N, N)); Hy = np.zeros((N, N))
    cy = N // 2; ys = np.arange(N)
    obs_x = np.linspace(8, 52, n_obs).round().astype(int)
    rec = np.zeros((n_obs, T)); fmax_in = 0.0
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

def ridge_fit(A, Y, lam=1e-2):
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])
    return np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y)

def ridge_pred(B, W):
    return np.hstack([B, np.ones((B.shape[0], 1))]) @ W

def ztr(Atr, Ate):
    mu, sd = Atr.mean(0), Atr.std(0) + 1e-9
    return (Atr - mu) / sd, (Ate - mu) / sd

CONFIGS = {
    "A база":          dict(n_obs=12, sp_w=8,  smax=0.15, nlin=False, ncomp=10),
    "B слушатели48":   dict(n_obs=48, sp_w=8,  smax=0.15, nlin=False, ncomp=24),
    "C высокий Q":     dict(n_obs=12, sp_w=12, smax=0.05, nlin=False, ncomp=10),
    "D нелин-чтение":  dict(n_obs=12, sp_w=8,  smax=0.15, nlin=True,  ncomp=10),
    "E всё вместе":    dict(n_obs=48, sp_w=12, smax=0.05, nlin=True,  ncomp=24),
}

def energy(recs):
    en = np.abs(recs)
    bins = np.array_split(np.arange(recs.shape[2]), 8)
    return np.hstack([en[:, :, b].mean(axis=2) for b in bins])

def fit_feats(recs, cfg):
    flat = recs.reshape(recs.shape[0], -1)
    mu = flat.mean(0)
    ncomp = min(cfg["ncomp"], flat.shape[0] - 1)
    V = np.linalg.svd(flat - mu, full_matrices=False)[2][:ncomp].T
    L = (flat - mu) @ V
    if not cfg["nlin"]:
        return L, (mu, V), None
    E = energy(recs)
    muE = E.mean(0)
    VE = np.linalg.svd(E - muE, full_matrices=False)[2][:10].T
    return np.hstack([L, (E - muE) @ VE]), (mu, V), (muE, VE)

def app_feats(recs, cfg, pca, pcaE):
    flat = recs.reshape(recs.shape[0], -1)
    mu, V = pca
    L = (flat - mu) @ V
    if not cfg["nlin"]:
        return L
    E = energy(recs)
    muE, VE = pcaE
    return np.hstack([L, (E - muE) @ VE])

def main():
    quick = "quick" in sys.argv[1:]
    NG = 48 if quick else 200
    n_sp = 2 if quick else 5
    ntr = NG * 2 // 3
    print(f"режим: {'QUICK' if quick else 'полный'}, коробок {NG}, сплитов {n_sp}")
    rng = np.random.default_rng(42)
    G = np.column_stack([rng.uniform(0.8, 2.4, NG), rng.uniform(0.8, 2.4, NG),
                         rng.uniform(0.6, 1.8, NG), rng.uniform(-8, 8, NG)])
    t0 = time.time()
    print(f"{'конфиг':16s} {'corr(цель2)':>12s} {'corr(gain)':>11s} {'цель2 mean':>11s}")
    for name, cfg in CONFIGS.items():
        R0 = np.zeros((NG, cfg["n_obs"], T)); R1 = np.zeros_like(R0)
        T2 = np.zeros(NG)
        for i, gm in enumerate(G):
            R0[i], _ = run_fdtd(tuple(gm), 0.0, cfg["n_obs"], cfg["sp_w"], cfg["smax"])
            R1[i], fm = run_fdtd(tuple(gm), 100.0, cfg["n_obs"], cfg["sp_w"], cfg["smax"])
            T2[i] = fm
        E0 = np.abs(R0).max(axis=2); EK = np.abs(R1).max(axis=2)
        gain = (EK / (E0 + 1e-12)).mean(1)
        rs_t2, rs_g = [], []
        for seed in range(n_sp):
            ii = np.random.default_rng(seed).permutation(NG)
            tr, te = ii[:ntr], ii[ntr:]
            Atr, pca, pcaE = fit_feats(R0[tr], cfg)        # fit только на train
            Ate = app_feats(R0[te], cfg, pca, pcaE)
            mu, sd = Atr.mean(0), Atr.std(0) + 1e-9
            Atrz, Atez = (Atr - mu) / sd, (Ate - mu) / sd
            rs_t2.append(corr(ridge_pred(Atez, ridge_fit(Atrz, T2[tr])), T2[te]))
            rs_g.append(corr(ridge_pred(Atez, ridge_fit(Atrz, gain[tr])), gain[te]))
        print(f"{name:16s} {np.mean(rs_t2):12.3f} {np.mean(rs_g):11.3f} "
              f"{T2.mean():11.1f}  (±{np.std(rs_t2):.3f})")
    print(f"итого: {time.time()-t0:.0f}с")

if __name__ == "__main__":
    main()
