#!/usr/bin/env python3
# feed3.py — охота v3: ансамбль вместо одиночной модели; цель v2 по окнам
# Запуск: python3 feed3.py [fresh]
import sys, os, time
import numpy as np

N_GRID, C = 61, 0.5
CACHE = "feed_data.npz"      # от feed.py: R, E0, EK (T=180)
CACHE2 = "feed3_data.npz"    # R240, T2 (T=240)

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

def run_fdtd(geom, kerr=0.0, T=180):
    N, c = N_GRID, C
    eps0 = make_eps(N, *geom); mask = sponge_mask(N)
    Ez = np.zeros((N, N)); Hx = np.zeros((N, N)); Hy = np.zeros((N, N))
    cy = N // 2; ys = np.arange(N)
    obs_y = np.linspace(10, 50, 12).round().astype(int)
    rec = np.zeros((12, T)); fmax_in = 0.0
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
        if kerr > 0 and t >= 100:
            fmax_in = max(fmax_in, float(np.abs(Ez[18:34, 20:42]).max()))
    return np.abs(rec).max(axis=1), rec, fmax_in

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

def pca_fit(A, n=10):
    mu = A.mean(0)
    Vt = np.linalg.svd(A - mu, full_matrices=False)[2]
    return mu, Vt[:n].T

def main():
    fresh = "fresh" in sys.argv[1:]
    t0 = time.time()

    # ---------- ЧАСТЬ A: охота на gain ансамблем ----------
    if fresh or not os.path.exists(CACHE):
        print("учу датасет T=180 (200 коробок x 2)")
        R, E0, EK = [], [], []
        rng = np.random.default_rng(42)
        G = np.column_stack([rng.uniform(0.8, 2.4, 200), rng.uniform(0.8, 2.4, 200),
                             rng.uniform(0.6, 1.8, 200), rng.uniform(-8, 8, 200)])
        for i, gm in enumerate(G):
            e0, rec, _ = run_fdtd(tuple(gm), 0.0)
            ek, _, _ = run_fdtd(tuple(gm), 100.0)
            R.append(rec.ravel()); E0.append(e0); EK.append(ek)
        R, E0, EK = map(np.array, (R, E0, EK))
        np.savez_compressed(CACHE, R=R, E0=E0, EK=EK)
    else:
        d = np.load(CACHE); R, E0, EK = d["R"], d["E0"], d["EK"]
    GAIN = (EK / (E0 + 1e-12)).mean(1)
    NG = R.shape[0]
    muR, V10 = pca_fit(R)
    P = (R - muR) @ V10

    idx = np.random.default_rng(7).permutation(NG)
    tr, te = idx[:160], idx[160:]
    Atr, Ate = ztr(P[tr], P[te])
    Ws = []
    for s in range(10):
        bt = np.random.default_rng(1000 + s).integers(0, len(tr), len(tr))
        Ws.append(ridge_fit(Atr[bt], GAIN[tr][bt]))
    pred_te = np.mean([ridge_pred(Ate, W) for W in Ws], axis=0)
    noise = (pred_te - GAIN[te]).std()
    print(f"ансамбль: corr тест {corr(pred_te, GAIN[te]):.3f}, "
          f"шум {noise:.4f}, разрешение {GAIN.std()/noise:.1f} сигм")

    env0_list = []
    Fmu, Fsd = P[tr].mean(0), P[tr].std(0) + 1e-9
    def feat_of(geom):
        e0, rec, _ = run_fdtd(tuple(geom), 0.0)
        env0_list.append(e0)
        return ((rec.ravel() - muR) @ V10 - Fmu) / Fsd
    def ens_pred(fz):
        return float(np.mean([ridge_pred(fz[None, :], W)[0] for W in Ws]))

    rng = np.random.default_rng(2027)
    npool = 600
    cands = np.column_stack([rng.uniform(0.8, 2.4, npool), rng.uniform(0.8, 2.4, npool),
                             rng.uniform(0.6, 1.8, npool), rng.uniform(-8, 8, npool)])
    feats = np.array([feat_of(c) for c in cands])
    preds = np.array([ens_pred(f) for f in feats])
    top = np.argsort(-preds)[:20].copy()
    LO = np.array([0.8, 0.8, 0.6, -8.0]); HI = np.array([2.4, 2.4, 1.8, 8.0])
    for gen in range(2):
        mutants = []
        for i in top:
            for _ in range(4):
                m = cands[i] + np.array([0.16, 0.16, 0.12, 0.8]) * rng.normal(size=4)
                mutants.append(np.clip(m, LO, HI))
        mutants = np.array(mutants)
        mf = np.array([feat_of(c) for c in mutants])
        mp = np.array([ens_pred(f) for f in mf])
        cands = np.vstack([cands, mutants]); feats = np.vstack([feats, mf])
        preds = np.concatenate([preds, mp]); top = np.argsort(-preds)[:20]
    print(f"кандидатов: {len(cands)}, {time.time()-t0:.0f}с (env0: {len(env0_list)})")

    act = np.zeros(len(cands))
    for i, c in enumerate(cands):
        ek, _, _ = run_fdtd(tuple(c), 100.0)
        act[i] = (ek / (env0_list[i] + 1e-12)).mean()
    print(f"верификация: {time.time()-t0:.0f}с")
    print(f"\n== A: corr на всех {len(cands)}: {corr(preds, act):.3f} ==")
    top20 = np.argsort(-preds)[:20]
    print(f"corr на топ-20: {corr(preds[top20], act[top20]):.3f}")
    true_top10 = set(np.argsort(-act)[:10].tolist())
    hits = len(true_top10 & set(np.argsort(-preds)[:30].tolist()))
    print(f"истинные топ-10 в предсказанном топ-30: {hits}/10")
    bi = int(np.argmax(act))
    print(f"лучший факт: {act.max():.3f} (train max {GAIN.max():.3f}) — "
          f"w1={cands[bi,0]:.2f} w2={cands[bi,1]:.2f} g={cands[bi,2]:.2f} dy={cands[bi,3]:.1f}, pred={preds[bi]:.3f}")
    print(f"pred spread [{preds.min():.3f}, {preds.max():.3f}] vs act [{act.min():.3f}, {act.max():.3f}]")

    # ---------- ЧАСТЬ B: цель v2 по окнам ----------
    if fresh or not os.path.exists(CACHE2):
        print("\nсчитаю R240/T2 (200 коробок x 2, T=240)")
        R240, T2 = [], []
        rng = np.random.default_rng(42)
        G = np.column_stack([rng.uniform(0.8, 2.4, 200), rng.uniform(0.8, 2.4, 200),
                             rng.uniform(0.6, 1.8, 200), rng.uniform(-8, 8, 200)])
        for i, gm in enumerate(G):
            _, rec0, _ = run_fdtd(tuple(gm), 0.0, T=240)
            _, _, fm = run_fdtd(tuple(gm), 100.0, T=240)
            R240.append(rec0); T2.append(fm)
            if (i + 1) % 100 == 0: print(f"  {i+1}/200, {time.time()-t0:.0f}с")
        R240, T2 = np.array(R240), np.array(T2)
        np.savez_compressed(CACHE2, R240=R240, T2=T2)
    else:
        d2 = np.load(CACHE2); R240, T2 = d2["R240"], d2["T2"]
    T2 = T2.reshape(-1)
    print(f"\n== B: цель v2 {T2.mean():.1f} ± {T2.std():.1f} "
          f"({T2.std()/T2.mean()*100:.0f}% разброс) ==")
    print(f"corr(gain, target2): {corr(GAIN, T2):.3f}")
    for Tw in [90, 120, 180, 240]:
        F = R240[:, :, :Tw].reshape(NG, -1)
        rs = []
        for seed in range(5):
            ii = np.random.default_rng(seed).permutation(NG)
            tr2, te2 = ii[:96], ii[96:128]
            mu2, V2 = pca_fit(F[tr2])
            A2, B2 = ztr((F[tr2]-mu2)@V2, (F[te2]-mu2)@V2)
            rs.append(corr(ridge_pred(B2, ridge_fit(A2, T2[tr2])), T2[te2]))
        print(f"  окно T={Tw:3d}: corr(target2) = {np.mean(rs):.3f} ± {np.std(rs):.3f}")
    print(f"итого: {time.time()-t0:.0f}с")

if __name__ == "__main__":
    main()
