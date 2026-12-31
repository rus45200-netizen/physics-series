#!/usr/bin/env python3
# reservoir.py — куб как аналоговый вычислитель (v2, честная)
# Запуск: python3 reservoir.py [N] [fresh]
import sys, os
import numpy as np

N_GRID, T_STEPS, C = 61, 180, 0.5
PCA_K = 10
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

def run_fdtd(geom, kerr=0.0, record=True):
    N, T, c = N_GRID, T_STEPS, C
    eps0 = make_eps(N, *geom); mask = sponge_mask(N)
    Ez = np.zeros((N, N)); Hx = np.zeros((N, N)); Hy = np.zeros((N, N))
    cy = N // 2; ys = np.arange(N)
    obs_y = np.linspace(10, 50, 12).round().astype(int)
    rec = np.zeros((12, T)) if record else None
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
        if record: rec[:, t] = Ez[52, obs_y]
    return np.abs(rec).max(axis=1) if record else None, rec

def phys(X):
    w1, w2, g, dy = X.T
    return np.column_stack([w1, w2, g, dy, w1 + w2, w1 * w2,
                            g / (w1 + w2), np.abs(w1 - w2)])

def ztr(Atr, Ate):
    mu, sd = Atr.mean(0), Atr.std(0) + 1e-9
    return (Atr - mu) / sd, (Ate - mu) / sd

def ridge_fit(A, Y, lam=1e-2):
    A1 = np.hstack([A, np.ones((A.shape[0], 1))])  # ловушка №62: свободный член
    return np.linalg.solve(A1.T @ A1 + lam * np.eye(A1.shape[1]), A1.T @ Y)

def ridge_pred(B, W):
    return np.hstack([B, np.ones((B.shape[0], 1))]) @ W

def corr(A, B):
    a, b = A.ravel() - A.mean(), B.ravel() - B.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def build(NG):
    rng = np.random.default_rng(42)
    G = np.column_stack([rng.uniform(0.8, 2.4, NG), rng.uniform(0.8, 2.4, NG),
                         rng.uniform(0.6, 1.8, NG), rng.uniform(-8, 8, NG)])
    X, R, Y = [], [], []
    for i, geom in enumerate(G):
        env0, rec = run_fdtd(tuple(geom), kerr=0.0)   # линейный прогон — признаки
        envK, _   = run_fdtd(tuple(geom), kerr=100.0) # керр-прогон — цель
        X.append(geom); R.append(rec.ravel()); Y.append(envK)
        if (i + 1) % 16 == 0: print(f"  коробка {i+1}/{NG}")
    return np.array(X), np.array(R), np.array(Y)

def load_cache():
    if not os.path.exists(CACHE): return None
    d = np.load(CACHE)
    if "X" in d and "R" in d and "Y" in d and d["X"].shape[1] == 4:
        return d["X"], d["R"], d["Y"]
    return None

def main():
    NG, fresh = 48, False
    for a in sys.argv[1:]:
        if a == "fresh": fresh = True
        elif a.isdigit(): NG = int(a)
    data = None if fresh else load_cache()
    if data is None:
        print(f"считаю датасет: {NG} коробок x 2 прогона (~2 мин)")
        data = build(NG)
        np.savez_compressed(CACHE, X=data[0], R=data[1], Y=data[2])
        print("кэш:", CACHE)
    X, R, Y = data
    print(f"датасет: {X.shape[0]} коробок, {R.shape[1]} показаний")

    idx = np.random.default_rng(7).permutation(X.shape[0])
    n_te = max(8, X.shape[0] // 6)
    tr, te = idx[n_te:], idx[:n_te]
    Rtr, Rte, Ytr, Yte = R[tr], R[te], Y[tr], Y[te]

    mu = Rtr.mean(0)
    U, S, Vt = np.linalg.svd(Rtr - mu, full_matrices=False)
    V = Vt[:PCA_K].T
    evr = (S[:PCA_K] ** 2).sum() / (S ** 2).sum()
    Ptr, Pte = ztr((Rtr - mu) @ V, (Rte - mu) @ V)
    Fph_tr, Fph_te = ztr(phys(X[tr]), phys(X[te]))

    print("\n== задача: по линейному отклику предсказать керр-отклик ==")
    print(f"== (тест {n_te} коробок; PCA покрывает {evr*100:.0f}% дисперсии) ==")
    preds = {}
    for name, A, B in [
        ("phys-признаки",  Fph_tr, Fph_te),
        ("резервуар",      Ptr, Pte),
        ("резервуар+phys", np.hstack([Ptr, Fph_tr]), np.hstack([Pte, Fph_te])),
    ]:
        pred = ridge_pred(B, ridge_fit(A, Ytr))
        preds[name] = pred
        print(f"  {name:15s}: corr={corr(pred, Yte):.3f}  "
              f"амплитуда x{pred.mean()/(Yte.mean()+1e-12):.2f}")

    env0, _ = run_fdtd(tuple(X[0]), kerr=0.0)
    envK, _ = run_fdtd(tuple(X[0]), kerr=100.0)
    rel = np.abs(envK - env0).sum() / (np.abs(env0).sum() + 1e-12)
    print(f"\nкерр k=100 меняет профиль на {rel*100:.0f}% — куб не матрица")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        pred = preds["резервуар"]
        fig, ax = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
        for k in range(4):
            ax[k // 2, k % 2].plot(Yte[k], "k-", label="куб (керр)")
            ax[k // 2, k % 2].plot(pred[k], "r.--", label="считыватель")
            ax[k // 2, k % 2].set_title(f"коробка {te[k]}: r={corr(pred[k], Yte[k]):.2f}")
        ax[0, 0].legend(fontsize=8)
        fig.suptitle("Предсказание керр-отклика по линейному")
        fig.tight_layout(); fig.savefig("reservoir_readout.png", dpi=110)
        print("график: reservoir_readout.png")
    except ImportError:
        print("matplotlib нет — график пропущен")

if __name__ == "__main__":
    main()
