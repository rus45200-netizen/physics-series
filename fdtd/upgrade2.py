#!/usr/bin/env python3
# upgrade2.py — раздельные читатели: gain из короткого окна, цель2 из полной записи
# Плюс свип числа компонент для конфигов B/D/E. Кэширует записи по конфигам.
# Запуск: python3 upgrade2.py
import os, time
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

def run_fdtd(geom, kerr, n_obs, sp_w, smax, T=240):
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

CONFIGS = {
    "B": dict(n_obs=48, sp_w=8,  smax=0.15),
    "C": dict(n_obs=12, sp_w=12, smax=0.05),
    "E": dict(n_obs=48, sp_w=12, smax=0.05),
}

def energy_feats(recs, ncomp=10):
    en = np.abs(recs)
    bins = np.array_split(np.arange(recs.shape[2]), 8)
    E = np.hstack([en[:, :, b].mean(axis=2) for b in bins])
    muE = E.mean(0)
    VE = np.linalg.svd(E - muE, full_matrices=False)[2][:ncomp].T
    return (E - muE) @ VE

def lin_feats(flat, ncomp):
    mu = flat.mean(0)
    V = np.linalg.svd(flat - mu, full_matrices=False)[2][:ncomp].T
    return (flat - mu) @ V

def cv_corr(F, Y, n_sp=5):
    NG = F.shape[0]
    rs = []
    for seed in range(n_sp):
        ii = np.random.default_rng(seed).permutation(NG)
        tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        rs.append(corr(ridge_pred((F[te] - mu) / sd,
                                  ridge_fit((F[tr] - mu) / sd, Y[tr])), Y[te]))
    return float(np.mean(rs))

def main():
    t0 = time.time()
    rng = np.random.default_rng(42)
    G = np.column_stack([rng.uniform(0.8, 2.4, 200), rng.uniform(0.8, 2.4, 200),
                         rng.uniform(0.6, 1.8, 200), rng.uniform(-8, 8, 200)])
    data = {}
    for name, cfg in CONFIGS.items():
        f = f"upg2_{name}.npz"
        if os.path.exists(f):
            d = np.load(f)
            data[name] = (d["R0"], d["R1"], d["T2"])
        else:
            Tb = 480 if name == "B" else T
            R0 = np.zeros((200, cfg["n_obs"], Tb)); R1 = np.zeros_like(R0)
            T2 = np.zeros(200)
            for i, gm in enumerate(G):
                R0[i], _ = run_fdtd(tuple(gm), 0.0, cfg["n_obs"], cfg["sp_w"], cfg["smax"], T=Tb)
                R1[i], fm = run_fdtd(tuple(gm), 100.0, cfg["n_obs"], cfg["sp_w"], cfg["smax"], T=Tb)
                T2[i] = fm
            np.savez_compressed(f, R0=R0, R1=R1, T2=T2)
            data[name] = (R0, R1, T2)
        print(f"  {name}: записи готовы, {time.time()-t0:.0f}с")

    # цели
    gains, T2s = {}, {}
    for name, (R0, R1, T2) in data.items():
        gains[name] = (np.abs(R1).max(axis=2) / (np.abs(R0).max(axis=2) + 1e-12)).mean(1)
        T2s[name] = T2

    print("\n== свип компонент: corr по конфигам ==")
    print(f"{'ncomp':>6s} {'B:цель2':>8s} {'B:gain':>7s} {'C:цель2':>8s} "
          f"{'E:цель2':>8s} {'E:gain':>7s}")
    for nc in [10, 24, 48, 96]:
        row = [f"{nc:6d}"]
        for name in ["B", "C", "E"]:
            R0, R1, T2 = data[name]
            flat = R0.reshape(200, -1)
            F = lin_feats(flat, nc)
            if name != "C":
                F = np.hstack([F, energy_feats(R0)])
            row.append(f"{cv_corr(F, T2s[name]):8.3f}")
            if name in ("B", "E"):
                row.append(f"{cv_corr(F, gains[name]):7.3f}")
            else:
                row.append(" " * 7)
        print(" ".join(row))

    # раздельные читатели на E: gain из раннего окна, цель2 из полной записи
    print("\n== E, раздельные читатели ==")
    R0, R1, T2 = data["E"]
    early = R0[:, :, :100].reshape(200, -1)
    full = R0.reshape(200, -1)
    Fe = np.hstack([lin_feats(early, 24), energy_feats(R0[:, :, :100])])
    Ff = np.hstack([lin_feats(full, 96), energy_feats(R0)])
    print(f"  gain    из раннего окна (24+10): corr = {cv_corr(Fe, gains['E']):.3f}")
    print(f"  цель2   из полной записи (96+10): corr = {cv_corr(Ff, T2):.3f}")

    # объединённый вектор: оба читателя из одной записи — это уже 'куб-вычислитель'
    print("\n== E, один прогон -> два выхода (куб как вычислитель) ==")
    Fall = np.hstack([Fe, Ff])
    print(f"  gain:  {cv_corr(Fall[:, :Fe.shape[1]], gains['E']):.3f}"
          f"   цель2: {cv_corr(Fall[:, Fe.shape[1]:], T2):.3f}")
    print(f"итого: {time.time()-t0:.0f}с")

if __name__ == "__main__":
    main()
