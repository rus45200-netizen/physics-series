#!/usr/bin/env python3
# scale.py — масштабное подтверждение: 200 коробок, кривая обучения, керр-профиль
# Запуск: python3 scale.py [fresh]
import sys, os, time
import numpy as np

N_GRID, T_STEPS, C = 61, 180, 0.5
CACHE = "scale_data.npz"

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

def run_fdtd(geom, kerr=0.0):
    N, T, c = N_GRID, T_STEPS, C
    eps0 = make_eps(N, *geom); mask = sponge_mask(N)
    Ez = np.zeros((N, N)); Hx = np.zeros((N, N)); Hy = np.zeros((N, N))
    cy = N // 2; ys = np.arange(N)
    obs_y = np.linspace(10, 50, 12).round().astype(int)
    rec = np.zeros((12, T))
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
    return np.abs(rec).max(axis=1), rec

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

def build(NG):
    t0 = time.time()
    rng = np.random.default_rng(42)
    G = np.column_stack([rng.uniform(0.8, 2.4, NG), rng.uniform(0.8, 2.4, NG),
                         rng.uniform(0.6, 1.8, NG), rng.uniform(-8, 8, NG)])
    X, R, E0, EK = [], [], [], []
    for i, geom in enumerate(G):
        e0, rec = run_fdtd(tuple(geom), kerr=0.0)
        ek, _ = run_fdtd(tuple(geom), kerr=100.0)
        X.append(geom); R.append(rec.ravel()); E0.append(e0); EK.append(ek)
        if (i + 1) % 50 == 0: print(f"  коробка {i+1}/{NG}, {time.time()-t0:.0f}с")
    X, R, E0, EK = map(np.array, (X, R, E0, EK))
    np.savez_compressed(CACHE, X=X, R=R, E0=E0, EK=EK)
    print(f"кэш: {CACHE}, {time.time()-t0:.0f}с")
    return X, R, E0, EK

def main():
    fresh = "fresh" in sys.argv[1:]
    if fresh or not os.path.exists(CACHE):
        print("считаю датасет: 200 коробок x 2 прогона")
        X, R, E0, EK = build(200)
    else:
        d = np.load(CACHE); X, R, E0, EK = d["X"], d["R"], d["E0"], d["EK"]
        if X.shape[0] < 200:
            print("кэш меньше 200 коробок — пересчитываю"); X, R, E0, EK = build(200)
    NG = X.shape[0]
    print(f"датасет: {NG} коробок, {R.shape[1]} показаний на коробку")

    gain = (EK / (E0 + 1e-12)).mean(axis=1)
    print(f"gain: средний {gain.mean():.3f}, разброс {gain.std():.3f} "
          f"({gain.std()/gain.mean()*100:.0f}%)")

    mu = R.mean(0)
    U, S, Vt = np.linalg.svd(R - mu, full_matrices=False)
    V = Vt[:10].T
    evr = (S[:10] ** 2).sum() / (S ** 2).sum()
    P = (R - mu) @ V
    print(f"PCA(10) покрывает {evr*100:.1f}% дисперсии")

    F = phys(X)
    curve = {"резервуар": [], "phys": []}
    print("\n== кривая обучения gain (5 случайных сплитов, тест 32 коробки) ==")
    for ntr in [16, 32, 48, 96, 160]:
        row = {}
        for name, feats in [("резервуар", P), ("phys", F)]:
            rs = []
            for seed in range(5):
                idx = np.random.default_rng(seed).permutation(NG)
                tr, te = idx[:ntr], idx[ntr:ntr+32]
                Atr, Ate = ztr(feats[tr], feats[te])
                W = ridge_fit(Atr, gain[tr])
                rs.append(corr(ridge_pred(Ate, W), gain[te]))
            row[name] = (np.mean(rs), np.std(rs))
            curve[name].append(np.mean(rs))
        print(f"  n_train={ntr:3d}: резервуар {row['резервуар'][0]:.3f}±{row['резервуар'][1]:.3f}"
              f"   phys {row['phys'][0]:.3f}±{row['phys'][1]:.3f}")

    print("\n== полный керр-профиль: предсказать остатки от среднего ==")
    meanK = EK.mean(0)
    resid = EK - meanK
    print(f"разброс остатков: {np.linalg.norm(resid, axis=1).mean()/np.linalg.norm(meanK)*100:.1f}% от профиля")
    prof = {}
    for name, feats in [("phys", F), ("резервуар", P), ("резервуар+phys", np.hstack([P, F]))]:
        rs = []
        for seed in range(5):
            idx = np.random.default_rng(seed).permutation(NG)
            tr, te = idx[:160], idx[160:]
            Atr, Ate = ztr(feats[tr], feats[te])
            W = ridge_fit(Atr, resid[tr])
            pred = ridge_pred(Ate, W)
            rs.append(np.mean([corr(pred[k], resid[te[k]]) for k in range(len(te))]))
        prof[name] = np.mean(rs)
        print(f"  {name:15s}: corr остатков = {np.mean(rs):.3f} ± {np.std(rs):.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ns = [16, 32, 48, 96, 160]
        ax[0].plot(ns, curve["резервуар"], "ro-", label="резервуар")
        ax[0].plot(ns, curve["phys"], "bs--", label="phys")
        ax[0].set_xscale("log"); ax[0].set_xlabel("обучающих коробок")
        ax[0].set_ylabel("corr(gain)"); ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[0].set_title("Кривая обучения: gain")
        ax[1].bar(["phys", "резервуар", "рез+\nphys"],
                  [prof["phys"], prof["резервуар"], prof["резервуар+phys"]],
                  color=["b", "r", "g"])
        ax[1].set_ylabel("corr остатков керр-профиля")
        ax[1].set_title("Полный керр-профиль из линейной записи")
        fig.tight_layout(); fig.savefig("scale_results.png", dpi=110)
        print("график: scale_results.png")
    except ImportError:
        print("matplotlib нет — график пропущен")

if __name__ == "__main__":
    main()
