#!/usr/bin/env python3
# feed.py — куб кормит куб: направленный поиск экстремальных коробок
# Запуск: python3 feed.py [fresh]
import sys, os, time
import numpy as np

N_GRID, T_STEPS, C = 61, 180, 0.5
CACHE = "feed_data.npz"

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
    R, E0, EK = [], [], []
    for i, geom in enumerate(G):
        e0, rec = run_fdtd(tuple(geom), 0.0)
        ek, _ = run_fdtd(tuple(geom), 100.0)
        R.append(rec.ravel()); E0.append(e0); EK.append(ek)
        if (i + 1) % 100 == 0: print(f"  коробка {i+1}/{NG}, {time.time()-t0:.0f}с")
    R, E0, EK = map(np.array, (R, E0, EK))
    np.savez_compressed(CACHE, R=R, E0=E0, EK=EK)
    print(f"кэш: {CACHE}, {time.time()-t0:.0f}с")
    return R, E0, EK

def main():
    fresh = "fresh" in sys.argv[1:]
    if fresh or not os.path.exists(CACHE):
        print("учу оценщика: 200 коробок x 2 прогона")
        R, E0, EK = build()
    else:
        d = np.load(CACHE); R, E0, EK = d["R"], d["E0"], d["EK"]
    NG = R.shape[0]
    gain_tr = (EK / (E0 + 1e-12)).mean(1)
    mu = R.mean(0)
    Vt = np.linalg.svd(R - mu, full_matrices=False)[2]
    V = Vt[:10].T
    P = (R - mu) @ V

    idx = np.random.default_rng(7).permutation(NG)
    tr, te = idx[:160], idx[160:]
    Atr, Ate = ztr(P[tr], P[te])
    W = ridge_fit(Atr, gain_tr[tr])
    print(f"оценщик готов: corr на тесте {corr(ridge_pred(Ate, W), gain_tr[te]):.3f}")
    print(f"диапазон train gain: [{gain_tr.min():.3f}, {gain_tr.max():.3f}]")

    rng = np.random.default_rng(2027)
    env0_list = []
    def model_gain(geom):
        e0, rec = run_fdtd(tuple(geom), 0.0)
        f = (rec.ravel() - mu) @ V
        env0_list.append(e0)
        return float(ridge_pred(f[None, :], W)[0])

    npool = 600
    cands = np.column_stack([rng.uniform(0.8, 2.4, npool), rng.uniform(0.8, 2.4, npool),
                             rng.uniform(0.6, 1.8, npool), rng.uniform(-8, 8, npool)])
    preds = np.array([model_gain(c) for c in cands])
    order = np.argsort(-preds)
    print(f"пул: {npool} линейных прогонов (1 линейный = 1 керр / 2 по цене)")

    LO = np.array([0.8, 0.8, 0.6, -8.0]); HI = np.array([2.4, 2.4, 1.8, 8.0])
    top = order[:20].copy()
    for gen in range(2):
        mutants = []
        for i in top:
            for _ in range(4):
                m = cands[i] + np.array([0.16, 0.16, 0.12, 0.8]) * rng.normal(size=4)
                mutants.append(np.clip(m, LO, HI))
        mutants = np.array(mutants)
        mp = np.array([model_gain(c) for c in mutants])
        cands = np.vstack([cands, mutants]); preds = np.concatenate([preds, mp])
        order = np.argsort(-preds); top = order[:20]
    print(f"после восхождений: {len(cands)} кандидатов")

    print("верифицирую всех керром (это честная проверка отбора)...")
    t0 = time.time()
    act = np.zeros(len(cands))
    for i, c in enumerate(cands):
        ek, _ = run_fdtd(tuple(c), 100.0)
        act[i] = (ek / (env0_list[i] + 1e-12)).mean()
    print(f"верификация: {time.time()-t0:.0f}с")

    print(f"\n== corr(предсказание, факт) на всех {len(cands)}: {corr(preds, act):.3f} ==")
    top20 = np.argsort(-preds)[:20]
    print(f"corr на топ-20 по предсказанию (режим отбора): {corr(preds[top20], act[top20]):.3f}")
    true_top10 = set(np.argsort(-act)[:10].tolist())
    hits = len(true_top10 & set(np.argsort(-preds)[:30].tolist()))
    print(f"истинные топ-10, пойманные в предсказанном топ-30: {hits}/10")
    bi = int(np.argmax(act)); wi = int(np.argmin(act))
    print(f"лучший факт: {act.max():.3f} (train max {gain_tr.max():.3f}) — "
          f"w1={cands[bi,0]:.2f} w2={cands[bi,1]:.2f} g={cands[bi,2]:.2f} dy={cands[bi,3]:.1f}, "
          f"pred={preds[bi]:.3f}")
    print(f"худший факт: {act.min():.3f} (train min {gain_tr.min():.3f}) — "
          f"w1={cands[wi,0]:.2f} w2={cands[wi,1]:.2f} g={cands[wi,2]:.2f} dy={cands[wi,3]:.1f}, "
          f"pred={preds[wi]:.3f}")

if __name__ == "__main__":
    main()
