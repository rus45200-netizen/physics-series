# reservoir_sweep.py — микроскоп для узкого места: признаки x M x lam
import os
import numpy as np

def load():
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.getcwd(), here, os.path.expanduser('~/physics-series/fdtd')):
        p1, p2 = os.path.join(d, 'cube_geoms.npy'), os.path.join(d, 'cube_Y.npy')
        if os.path.exists(p1) and os.path.exists(p2):
            return np.load(p1), np.load(p2)
    return None, None

G, Y = load()
if G is None:
    print("не нашёл cube_geoms.npy / cube_Y.npy")
    raise SystemExit
if G.shape[0] != Y.shape[0]:
    print("ловушка №35: датасет битый — разной длины")
    raise SystemExit
print(f"датасет: {G.shape[0]} коробок, {G.shape[1]} параметров -> {Y.shape[1]} точек")

idx = np.random.default_rng(7).permutation(G.shape[0])
Xte, Yte = G[idx[:16]], Y[idx[:16]]
pool = idx[16:]

def feats(X, mode):
    if mode == 'base':
        return (X - X.mean(0)) / (X.std(0) + 1e-9)
    w1, w2, g = X[:, 0], X[:, 1], X[:, 2]
    F = np.column_stack([w1, w2, g, w1 + w2, w1 * w2,
                         g / (w1 + w2), np.abs(w1 - w2)])
    return (F - F.mean(0)) / (F.std(0) + 1e-9)

def rff(Xtr, Ytr, Xq, M=128, lam=1e-2, seed=0):
    r1, r2 = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    W = r1.normal(size=(Xtr.shape[1], M)) / np.sqrt(Xtr.shape[1])
    b = r2.uniform(0, 2 * np.pi, M)
    Phi = lambda A: np.cos(A @ W + b) * np.sqrt(2.0 / M)
    A, B = Phi(Xtr), Phi(Xq)
    Wout = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Ytr)
    return B @ Wout

def score(P, Ytrue):
    Pn = P / (np.abs(P).max(axis=1, keepdims=True) + 1e-12)
    Tn = Ytrue / (np.abs(Ytrue).max(axis=1, keepdims=True) + 1e-12)
    corr = []
    for p, t in zip(Pn, Tn):
        corr.append(0.0 if (p.std() < 1e-12 or t.std() < 1e-12)
                    else np.corrcoef(p, t)[0, 1])
    return float(np.mean(corr)), float(np.sqrt(((Pn - Tn) ** 2).mean()))

base_P = np.tile(Y[pool].mean(0), (len(Xte), 1))
cb, eb = score(base_P, Yte)
print(f"\n{'вариант':<24} | корр  | ошибка  (база: {eb:.3f})")
rows = []
for mode in ('base', 'phys'):
    for M in (128, 256, 512):
        for lam in (1e-3, 1e-2, 1e-1):
            cs, es = [], []
            for seed in range(3):
                Xtr, Xq = feats(G[pool], mode), feats(Xte, mode)
                c, e = score(rff(Xtr, Y[pool], Xq, M=M, lam=lam, seed=seed), Yte)
                cs.append(c); es.append(e)
            cm, em = float(np.mean(cs)), float(np.mean(es))
            rows.append((f"{mode} M={M} lam={lam:.0e}", cm, em))
            print(f"{rows[-1][0]:<24} | {cm:.3f} | {em:.3f}")
best = min(rows, key=lambda r: r[2])
gain = (eb - best[2]) / eb * 100
print(f"\nлучший: {best[0]} — корр {best[1]:.3f}, ошибка {best[2]:.3f}")
print(f"против базы: ошибка {eb:.3f} -> {best[2]:.3f} ({gain:.0f}% срезано)")
print(f"вчерашний рекорд RFF (N=80, lam=1e-3): ошибка 0.142")
