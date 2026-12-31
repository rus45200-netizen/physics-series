#!/usr/bin/env python3
# window.py — длина окна T, загадка насыщения и два режима коробки
# Запуск: python3 window.py [fresh]
import sys, os, time
import numpy as np

N_GRID, C, T_FULL = 61, 0.5, 240
KS_MYSTERY = [100, 300]
TS = [60, 90, 120, 150, 180, 240]
CACHE = "window_data.npz"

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

def run_fdtd(geom, kerr=0.0, T=T_FULL, locate=False):
    N, c = N_GRID, C
    eps0 = make_eps(N, *geom); mask = sponge_mask(N)
    Ez = np.zeros((N, N)); Hx = np.zeros((N, N)); Hy = np.zeros((N, N))
    cy = N // 2; ys = np.arange(N)
    obs_y = np.linspace(10, 50, 12).round().astype(int)
    rec = np.zeros((12, T)); fmax_curve = np.zeros(T); where = (0, 0)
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
        fmax_curve[t] = np.abs(Ez).max()
        if locate: where = np.unravel_index(np.abs(Ez).argmax(), Ez.shape)
    return rec, fmax_curve, where

def build(NG=200):
    t0 = time.time()
    rng = np.random.default_rng(42)
    G = np.column_stack([rng.uniform(0.8, 2.4, NG), rng.uniform(0.8, 2.4, NG),
                         rng.uniform(0.6, 1.8, NG), rng.uniform(-8, 8, NG)])
    X, R, RK, FM = [], [], [], []
    for i, geom in enumerate(G):
        rec0, _, _ = run_fdtd(tuple(geom), 0.0)
        recs, curves = [], []
        for k in KS_MYSTERY:
            recK, fmc, _ = run_fdtd(tuple(geom), float(k))
            recs.append(recK); curves.append(fmc)
        X.append(geom); R.append(rec0.ravel()); RK.append(recs); FM.append(curves)
        if (i + 1) % 50 == 0: print(f"  коробка {i+1}/{NG}, {time.time()-t0:.0f}с")
    X, R, RK, FM = map(np.array, (X, R, RK, FM))
    np.savez_compressed(CACHE, X=X, R=R, RK=RK, FM=FM, KS=np.array(KS_MYSTERY))
    print(f"кэш: {CACHE}, {time.time()-t0:.0f}с")
    return X, R, RK, FM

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

def main():
    if "fresh" in sys.argv[1:] or not os.path.exists(CACHE):
        print("считаю датасет: 200 коробок x 3 прогона (T=240)")
        X, R, RK, FM = build()
    else:
        d = np.load(CACHE)
        X, R, RK, FM = d["X"], d["R"], d["RK"], d["FM"]
        if RK.ndim != 4:
            print("кэш без керр-записей — пересчитываю"); X, R, RK, FM = build()
    NG, TT = X.shape[0], RK.shape[3]
    env0 = np.abs(R.reshape(NG, 12, TT))
    envK = np.abs(RK)                      # (200, 2, 12, T)

    # === загадка mean=max: где живёт максимум? ===
    print("\n== загадка mean=max: где максимум поля? ==")
    for gi in [0, 50, 150]:
        _, _, wh = run_fdtd(tuple(X[gi]), 300.0, 240, locate=True)
        print(f"  коробка {gi}: max при k=300 в точке (y={wh[0]}, x={wh[1]})")
    Ez = run_fdtd(tuple(X[0]), 300.0, 240)[0]
    outside = Ez.copy(); outside[8:13, :] = 0.0
    print(f"  k=300: max в строке источника {np.abs(Ez[8:13,:]).max():.1f}, "
          f"вне её {np.abs(outside).max():.1f}  <- максимум НЕ о коробке")

    print("\n== кривая max|Ez| по времени (среднее ± разброс по коробкам) ==")
    for j, k in enumerate(KS_MYSTERY):
        parts = []
        for t in [90, 120, 180, 210, TT - 1]:
            m, s = FM[:, j, t].mean(), FM[:, j, t].std()
            parts.append(f"t={t:3d}: {m:6.1f}±{s:6.1f} ({s/(m+1e-12)*100:4.1f}%)")
        print(f"  k={k}: " + " | ".join(parts))

    # === gain по окнам ===
    gains = {}
    print("\n== gain по длине окна T ==")
    for j, k in enumerate(KS_MYSTERY):
        row = []
        for T in TS:
            g0 = env0[:, :, :T].max(axis=2)
            gK = envK[:, j, :, :T].max(axis=2)
            gains[(j, T)] = (gK / (g0 + 1e-12)).mean(axis=1)
            row.append(f"T={T:3d}: {gains[(j, T)].mean():.3f}±{gains[(j, T)].std():.3f}")
        print(f"  k={k}: " + " | ".join(row))
    print("  (T<90: до прихода волны, там шум ~1e-14 — не интерпретировать)")

    # === корреляция ранжирований между окнами (k=100) ===
    print("\n== корреляция gain между окнами (k=100, все коробки) ==")
    print("       " + "".join(f"T={t:<6d}" for t in TS))
    for Ta in TS:
        row = "   ".join(f"{corr(gains[(0, Ta)], gains[(0, Tb)]):+.3f}" for Tb in TS)
        print(f"  T={Ta:<4d} {row}")

    # === перенос между окнами (резервуар, 5 сплитов) ===
    mu = R.mean(0)
    Vt = np.linalg.svd(R - mu, full_matrices=False)[2]
    P = (R - mu) @ Vt[:10].T
    print("\n== перенос между окнами: обучение на T -> предсказание (резервуар, k=100) ==")
    for T_train in TS:
        acc = {Tt: [] for Tt in TS}
        for seed in range(5):
            idx = np.random.default_rng(seed).permutation(NG)
            tr, te = idx[:96], idx[96:128]
            Atr, Ate = ztr(P[tr], P[te])
            W = ridge_fit(Atr, gains[(0, T_train)][tr])
            for Tt in TS:
                acc[Tt].append(corr(ridge_pred(Ate, W), gains[(0, Tt)][te]))
        print(f"  обучено T={T_train:3d}: " + "  ".join(
            f"->{Tt}: {np.mean(acc[Tt]):+.3f}" for Tt in TS))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2))
        t = np.arange(TT)
        for j, k in enumerate(KS_MYSTERY):
            m, s = FM[:, j].mean(0), FM[:, j].std(0)
            ax[0].plot(t, m, label=f"k={k}")
            ax[0].fill_between(t, m - s, m + s, alpha=0.2)
        ax[0].set_xlabel("шаг"); ax[0].set_ylabel("max|Ez| (строка источника)")
        ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[0].set_title("Поле у источника: универсальный аттрактор")
        M = np.zeros((len(TS), len(TS)))
        for a, Ta in enumerate(TS):
            for b, Tb in enumerate(TS):
                M[a, b] = corr(gains[(0, Ta)], gains[(0, Tb)])
        im = ax[1].imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
        ax[1].set_xticks(range(len(TS)), [str(t_) for t_ in TS])
        ax[1].set_yticks(range(len(TS)), [str(t_) for t_ in TS])
        for a in range(len(TS)):
            for b in range(len(TS)):
                ax[1].text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=8)
        ax[1].set_title("corr(gain) между окнами, k=100")
        fig.colorbar(im, ax=ax[1], shrink=0.8)
        fig.tight_layout(); fig.savefig("window_results.png", dpi=110)
        print("\nграфик: window_results.png")
    except ImportError:
        print("matplotlib нет — график пропущен")

if __name__ == "__main__":
    main()
