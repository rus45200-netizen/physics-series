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

def cv_corrs(F, Y, n_sp=5):
    NG = F.shape[0]
    rs = []
    for seed in range(n_sp):
        ii = np.random.default_rng(seed).permutation(NG)
        tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        rs.append(corr(ridge_pred((F[te] - mu) / sd,
                    ridge_fit((F[tr] - mu) / sd, Y[tr])), Y[te]))
    return np.array(rs)

def cv_corrs_raw(flat, recs, Y, ncomp=48, n_sp=50):
    NG = flat.shape[0]
    E = np.abs(recs)
    bins = np.array_split(np.arange(recs.shape[2]), 8)
    E = np.hstack([E[:, :, b].mean(axis=2) for b in bins])
    rs = []
    for seed in range(n_sp):
        ii = np.random.default_rng(seed).permutation(NG)
        tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
        mu = flat[tr].mean(0)
        V = np.linalg.svd(flat[tr] - mu, full_matrices=False)[2][:ncomp].T
        Fl_tr = (flat[tr] - mu) @ V
        Fl_te = (flat[te] - mu) @ V
        muE = E[tr].mean(0)
        VE = np.linalg.svd(E[tr] - muE, full_matrices=False)[2][:10].T
        F_tr = np.hstack([Fl_tr, (E[tr] - muE) @ VE])
        F_te = np.hstack([Fl_te, (E[te] - muE) @ VE])
        m, sd = F_tr.mean(0), F_tr.std(0) + 1e-9
        rs.append(corr(ridge_pred((F_te - m) / sd,
                    ridge_fit((F_tr - m) / sd, Y[tr])), Y[te]))
    return np.array(rs)

def cv_raw_multi(specs, Y, n_sp=50):
    """specs: список (flat, recs|None, ncomp); PCA строится на train"""
    NG = specs[0][0].shape[0]
    Es = []
    for flat, recs, ncomp in specs:
        if recs is None:
            Es.append(None)
        else:
            E = np.abs(recs)
            bins = np.array_split(np.arange(recs.shape[2]), 8)
            Es.append(np.hstack([E[:, :, b].mean(axis=2) for b in bins]))
    rs = []
    for seed in range(n_sp):
        ii = np.random.default_rng(seed).permutation(NG)
        tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
        ctr, cte = [], []
        for (flat, recs, ncomp), E in zip(specs, Es):
            mu = flat[tr].mean(0)
            V = np.linalg.svd(flat[tr] - mu, full_matrices=False)[2][:ncomp].T
            ctr.append((flat[tr] - mu) @ V)
            cte.append((flat[te] - mu) @ V)
            if E is not None:
                muE = E[tr].mean(0)
                VE = np.linalg.svd(E[tr] - muE, full_matrices=False)[2][:10].T
                ctr.append((E[tr] - muE) @ VE)
                cte.append((E[te] - muE) @ VE)
        F_tr, F_te = np.hstack(ctr), np.hstack(cte)
        m, sd = F_tr.mean(0), F_tr.std(0) + 1e-9
        rs.append(corr(ridge_pred((F_te - m) / sd,
                    ridge_fit((F_tr - m) / sd, Y[tr])), Y[te]))
    return np.array(rs)

def cv_corr(F, Y, n_sp=5):
    NG = F.shape[0]
    rs = []
    for seed in range(n_sp):
        ii = np.random.default_rng(seed).permutation(NG)
        tr, te = ii[:NG * 2 // 3], ii[NG * 2 // 3:]
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-9
        rs.append(corr(ridge_pred((F[te] - mu) / sd,
                                  ridge_fit((F[tr] - mu) / sd, Y[tr])), Y[te]))
    return float(cv_corrs(F, Y, n_sp).mean())

def main():
    t0 = time.time()
    rng = np.random.default_rng(42)
    NG = 400
    G = np.column_stack([rng.uniform(0.8, 2.4, NG), rng.uniform(0.8, 2.4, NG),
                         rng.uniform(0.6, 1.8, NG), rng.uniform(-8, 8, NG)])
    data = {}
    for name, cfg in CONFIGS.items():
        f = f"upg2_{name}.npz"
        if os.path.exists(f):
            d = np.load(f)
            data[name] = (d["R0"], d["R1"], d["T2"])
        else:
            Tb = 480
            R0 = np.zeros((NG, cfg["n_obs"], Tb)); R1 = np.zeros_like(R0)
            T2 = np.zeros(NG)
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
            flat = R0.reshape(NG, -1)
            spec = (flat, None if name == "C" else R0, nc)
            rs = cv_raw_multi([spec], T2s[name], n_sp=50)
            row.append(f"{rs.mean():.3f}±{rs.std():.2f}")
            if name in ("B", "E"):
                rs2 = cv_raw_multi([spec], gains[name], n_sp=50)
                row.append(f"{rs2.mean():.3f}±{rs2.std():.2f}")
            else:
                row.append(" " * 7)
        print(" ".join(row))


    # раздельные читатели на E: gain из раннего окна, цель2 из полной записи
    print("\n== E, раздельные читатели ==")
    R0, R1, T2 = data["E"]
    early = R0[:, :, :100].reshape(NG, -1)
    full = R0.reshape(NG, -1)
    # --- ВРЕЗКА: сон кубов (SLEEP=доля спящих, seed 777 фиксирован) ---
    SLEEP = float(os.environ.get("SLEEP", "0.0"))
    if SLEEP > 0:
        if os.environ.get('ADDR'):
            _сп = np.loadtxt(os.environ['ADDR'], dtype=int)[:int(SLEEP * NG)]
        else:
            _сп = np.random.default_rng(777).choice(NG, int(SLEEP * NG), replace=False)
        _м = np.ones(NG, bool); _м[_сп] = False
        early = early * _м[:, None]; full = full * _м[:, None]
        print(f"сон: {len(_сп)} из {NG} кубов усыплены (seed 777, доля {SLEEP:.0%})")

    spec_e = (early, R0[:, :, :100], 24)
    spec_f = (full, R0, 48)
    rsE = cv_raw_multi([spec_e], gains["E"], n_sp=50)
    print(f"  gain   из раннего окна (24+10): corr = {rsE.mean():.3f} ± {rsE.std():.3f}")
    rsF = cv_raw_multi([spec_f], T2, n_sp=50)
    print(f"  цель2  из полной записи (48+10): corr = {rsF.mean():.3f} ± {rsF.std():.3f}")
    print("== E, один прогон -> два выхода (куб как вычислитель) ==")
    rsG = cv_raw_multi([spec_e, spec_f], gains["E"], n_sp=50)
    rsT = cv_raw_multi([spec_e, spec_f], T2, n_sp=50)
    print(f"  gain:  {rsG.mean():.3f} ± {rsG.std():.3f}"
          f"  цель2: {rsT.mean():.3f} ± {rsT.std():.3f}")

    print(f"итого: {time.time()-t0:.0f}с")

if __name__ == "__main__":
    main()
