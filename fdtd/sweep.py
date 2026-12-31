#!/usr/bin/env python3
# sweep.py — свип по силе керра: стабильность, отрыв, перенос между k
# Запуск: python3 sweep.py [fresh]
import sys, os, time
import numpy as np

N_GRID, T_STEPS, C = 61, 180, 0.5
KS = [10, 30, 100, 300, 1000]
CACHE = "sweep_data.npz"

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

def sponge_mask(N, width=8, smax=0.15):
    m = np.ones((N, N)); ramp = np.linspace(0, smax, width)
    for k in range(width):
        v = 1.0 - ramp[k]
        m[k, :] *= v; m[N-1-k, :] *= v; m[:, k] *= v; m[:, N-1-k] *= v
    return m

def run_fdtd(geom, kerr=0.0, want_max=False):
    N, T, c = N_GRID, T_STEPS, C
    eps0 = make_eps(N, *geom); mask = sponge_mask(N)
    Ez = np.zeros((N, N)); Hx = np.zeros((N, N)); Hy = np.zeros((N, N))
    cy = N // 2; ys = np.arange(N)
    obs_y = np.linspace(10, 50, 12).round().astype(int)
    rec = np.zeros((12, T)); fmax = 0.0
    for t in range(T):
        src = np.exp(-((t - 20) / 6.0) ** 2)
        Ez[10, :] += src * np.exp(-((ys - cy) / 10.0) ** 2)
        Hx[:, :-1] += -c * (Ez[:, 1:] - Ez[:, :-1])
        Hy[:-1, :] +=  c * (Ez[1:, :] - Ez[:-1, :])
        dHy = np.zeros_like(Ez); dHy[1:, :] = Hy[1:, :] - Hy[:-1, :]
        dHx = np.zeros_like(Ez); dHx[:, 1:] = Hx[:, 1:] - Hx[:, :-1]
        curl = dHy - dHx
        eps_eff = eps0 * (1.0 + kerr * Ez ** 2) if kerr > 0 else eps0
        Ez[1:-1, 1:-1] += (c / eps_eff[1:-1, 1:-1]) * curl[1:-1, 1:-1]
        Ez *= mask; Hx *= mask; Hy *= mask
        rec[:, t] = Ez[52, obs_y]
        if want_max: fmax = max(fmax, float(np.abs(Ez).max()))
    return np.abs(rec).max(axis=1), rec, fmax

def phys(X):
    w1, w2, g, dy = X.T
    return np.column_stack([w1, w2, g, dy, w1 + w2, w1 * w2,
                            g / (w1 + w2), np.abs(w1 - w2)])

def ztr(Atr, Ate):
    mu, sd = Atr.mean(0), Atr.std(0) + 1e-9
    return (Atr - mu) / sd, (Ate - mu) / sd

def ridge_fit(A, Y, lam=1e-2):
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])
    return np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y)

def ridge_pred(B, W):
    return np.hstack([B, np.ones((B.shape[0], 1))]) @ W

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def build(NG=200):
    t0 = time.time()
    rng = np.random.default_rng(42)
    G = np.column_stack([rng.uniform(0.8, 2.4, NG), rng.uniform(0.8, 2.4, NG),
                         rng.uniform(0.6, 1.8, NG), rng.uniform(-8, 8, NG)])
    X, R, E0, EK, FMAX = [], [], [], [], []
    for i, geom in enumerate(G):
        e0, rec, _ = run_fdtd(tuple(geom), 0.0)
        eks, fms = [], []
        for k in KS:
            ek, _, fm = run_fdtd(tuple(geom), float(k), want_max=True)
            eks.append(ek); fms.append(fm)
        X.append(geom); R.append(rec.ravel()); E0.append(e0)
        EK.append(eks); FMAX.append(fms)   # №68: списки равной длины на коробку
        if (i + 1) % 50 == 0: print(f"  коробка {i+1}/{NG}, {time.time()-t0:.0f}с")
    X, R, E0, EK, FMAX = map(np.array, (X, R, E0, EK, FMAX))
    np.savez_compressed(CACHE, X=X, R=R, E0=E0, EK=EK, FMAX=FMAX, KS=np.array(KS))
    print(f"кэш: {CACHE}, {time.time()-t0:.0f}с")
    return X, R, E0, EK, FMAX

def main():
    if "fresh" in sys.argv[1:] or not os.path.exists(CACHE):
        print("считаю датасет: 200 коробок x 6 прогонов")
        X, R, E0, EK, FMAX = build()
    else:
        d = np.load(CACHE); X, R, E0, EK, FMAX = d["X"], d["R"], d["E0"], d["EK"], d["FMAX"]
        if X.shape[0] != 200 or EK.ndim != 3:
            print("кэш не той формы — пересчитываю"); X, R, E0, EK, FMAX = build()
    NG = X.shape[0]
    print(f"датасет: {NG} коробок, k = {KS}")

    FM = FMAX.reshape(NG, len(KS))   # №68: плоский список -> матрица
    print("\n== стабильность: максимальное поле за прогон ==")
    for j, k in enumerate(KS):
        print(f"  k={k:5d}: max|Ez| среднее {FM[:, j].mean():.1f}, макс {FM[:, j].max():.1f}")
    print("  (поле в керр-режиме растёт до конца окна — самофокусировка, окно ранняя стадия)")

    gain = (EK / (E0[:, None, :] + 1e-12)).mean(axis=2)
    print("\n== gain по силе керра ==")
    for j, k in enumerate(KS):
        print(f"  k={k:5d}: gain {gain[:, j].mean():.3f} ± {gain[:, j].std():.3f}")

    mu = R.mean(0)
    U, S, Vt = np.linalg.svd(R - mu, full_matrices=False)
    P = (R - mu) @ Vt[:10].T
    F = phys(X)

    print("\n== отрыв резервуара от phys по k (n_train=96, тест 32, 5 сплитов) ==")
    curve_r, curve_p = [], []
    for j, k in enumerate(KS):
        rr, rp = [], []
        for seed in range(5):
            idx = np.random.default_rng(seed).permutation(NG)
            tr, te = idx[:96], idx[96:128]
            Atr, Ate = ztr(P[tr], P[te]); Btr, Bte = ztr(F[tr], F[te])
            rr.append(corr(ridge_pred(Ate, ridge_fit(Atr, gain[tr, j])), gain[te, j]))
            rp.append(corr(ridge_pred(Bte, ridge_fit(Btr, gain[tr, j])), gain[te, j]))
        curve_r.append(np.mean(rr)); curve_p.append(np.mean(rp))
        print(f"  k={k:5d}: резервуар {np.mean(rr):.3f}±{np.std(rr):.3f}"
              f"   phys {np.mean(rp):.3f}±{np.std(rp):.3f}")

    print("\n== перенос: обучение на k=100 -> предсказание других k (резервуар) ==")
    j0 = KS.index(100)
    transf = []
    for j, k in enumerate(KS):
        rs = []
        for seed in range(5):
            idx = np.random.default_rng(seed).permutation(NG)
            tr, te = idx[:96], idx[96:128]
            Atr, Ate = ztr(P[tr], P[te])
            rs.append(corr(ridge_pred(Ate, ridge_fit(Atr, gain[tr, j0])), gain[te, j]))
        transf.append(np.mean(rs))
        print(f"  предсказать k={k:5d}: corr={np.mean(rs):.3f}±{np.std(rs):.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ks = np.array(KS)
        ax[0].plot(ks, curve_r, "ro-", label="резервуар")
        ax[0].plot(ks, curve_p, "bs--", label="phys")
        ax[0].set_xscale("log"); ax[0].set_xlabel("сила керра k")
        ax[0].set_ylabel("corr(gain)"); ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[0].set_title("Отрыв по силе нелинейности")
        ax[1].plot(ks, transf, "go-")
        ax[1].set_xscale("log"); ax[1].set_xlabel("целевой k")
        ax[1].set_ylabel("corr(gain)"); ax[1].grid(alpha=0.3)
        ax[1].set_title("Перенос: обучение на k=100")
        fig.tight_layout(); fig.savefig("sweep_results.png", dpi=110)
        print("\nграфик: sweep_results.png")
    except ImportError:
        print("matplotlib нет — график пропущен")

if __name__ == "__main__":
    main()
