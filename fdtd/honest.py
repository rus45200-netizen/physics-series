#!/usr/bin/env python3
# honest.py — честная оценка резервуара (v2, проверена в песочнице)
# Запуск: python3 honest.py   (нужен кэш reservoir_data.npz от reservoir.py)
import os
import numpy as np

N_GRID, T_STEPS, C = 61, 180, 0.5
CACHE = "reservoir_data.npz"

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

def run_kerr(geom):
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
        eps_eff = eps0 * (1.0 + 100.0 * Ez ** 2)
        Ez[1:-1, 1:-1] += (c / eps_eff[1:-1, 1:-1]) * curl[1:-1, 1:-1]
        Ez *= mask; Hx *= mask; Hy *= mask
        rec[:, t] = Ez[52, obs_y]
    return np.abs(rec).max(axis=1)

def phys(X):
    w1, w2, g, dy = X.T
    return np.column_stack([w1, w2, g, dy, w1 + w2, w1 * w2,
                            g / (w1 + w2), np.abs(w1 - w2)])

def ztr(Atr, Ate):
    mu, sd = Atr.mean(0), Atr.std(0) + 1e-9
    return (Atr - mu) / sd, (Ate - mu) / sd

def ridge_fit(A, Y, lam=1e-2):
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])   # №62: интерсепт обязателен
    return np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y)

def ridge_pred(B, W):
    return np.hstack([B, np.ones((B.shape[0], 1))]) @ W

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def main():
    if not os.path.exists(CACHE):
        print("нет кэша reservoir_data.npz — сначала запусти reservoir.py"); return
    d = np.load(CACHE)
    X, R = d["X"], d["R"]
    NG = X.shape[0]
    # №67: записи в кэше вытянуты — огибающую достаём через reshape
    env0 = np.abs(R.reshape(NG, 12, -1)).max(axis=2)   # (48, 12)
    print(f"датасет: {NG} коробок; считаю керр-прогоны (~1 мин)")
    envK = np.array([run_kerr(tuple(x)) for x in X])   # (48, 12)
    gain = (envK / (env0 + 1e-12)).mean(axis=1)        # №66: обе (48,12), оси сходятся

    rel = np.abs(envK - envK.mean(0)).sum(axis=1) / (np.abs(envK.mean(0)).sum() + 1e-12)
    print(f"разброс керр-профилей между коробками: {rel.mean()*100:.1f}%")
    print(f"gain: средний {gain.mean():.3f}, разброс {gain.std():.3f} ({gain.std()/gain.mean()*100:.0f}%)")

    idx = np.random.default_rng(7).permutation(NG)
    n_te = max(8, NG // 6)
    tr, te = idx[n_te:], idx[:n_te]

    mu = R[tr].mean(0)
    U, S, Vt = np.linalg.svd(R[tr] - mu, full_matrices=False)
    V = Vt[:10].T
    Ptr, Pte = ztr((R[tr] - mu) @ V, (R[te] - mu) @ V)
    Ftr, Fte = ztr(phys(X[tr]), phys(X[te]))

    print("\n== задача 1: геометрия -> линейная огибающая ==")
    W = ridge_fit(Ftr, env0[tr]); p = ridge_pred(Fte, W)
    r1 = np.mean([corr(p[k], env0[te[k]]) for k in range(n_te)])
    print(f"  phys: средняя corr по коробкам = {r1:.3f}")

    print("\n== задача 2: предсказать керр-множитель gain ==")
    res = {}
    for name, A, B in [("phys", Ftr, Fte), ("резервуар", Ptr, Pte),
                       ("резервуар+phys", np.hstack([Ptr, Ftr]), np.hstack([Pte, Fte]))]:
        Wg = ridge_fit(A, gain[tr]); g_pred = ridge_pred(B, Wg)
        res[name] = (g_pred, corr(g_pred, gain[te]))
        print(f"  {name:15s}: corr={res[name][1]:.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        g_pred, _ = res["резервуар"]
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.plot(gain[te], g_pred, "ro")
        lims = [gain[te].min()*0.98, gain[te].max()*1.02]
        ax.plot(lims, lims, "k--", lw=1)
        ax.set_xlabel("gain: куб"); ax.set_ylabel("gain: считыватель")
        ax.set_title(f"корр = {res['резервуар'][1]:.3f}")
        fig.tight_layout(); fig.savefig("honest_gain.png", dpi=110)
        print("график: honest_gain.png")
    except ImportError:
        print("matplotlib нет — график пропущен")

if __name__ == "__main__":
    main()
