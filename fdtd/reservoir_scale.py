# reservoir_scale.py — кривые обучения: сколько коробок нужно гадалкам
import os
import numpy as np

rng = np.random.default_rng(7)

def load():
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (os.getcwd(), here, os.path.expanduser('~/physics-series/fdtd')):
        p1 = os.path.join(d, 'cube_geoms.npy')
        p2 = os.path.join(d, 'cube_Y.npy')
        if os.path.exists(p1) and os.path.exists(p2):
            return np.load(p1), np.load(p2), d
    return None, None, None

G, Y, where = load()
if G is None:
    print("не нашёл cube_geoms.npy / cube_Y.npy — запусти из папки с датасетом")
    raise SystemExit
if G.shape[0] != Y.shape[0]:
    print("ловушка №35: геометрии и отклики разной длины — датасет битый")
    raise SystemExit
print(f"датасет: {G.shape[0]} коробок, {G.shape[1]} параметров -> {Y.shape[1]} точек (папка: {where})")

idx = rng.permutation(G.shape[0])
Xte, Yte = G[idx[:16]], Y[idx[:16]]
pool = idx[16:]

def rff(Xtr, Ytr, Xq, M=128, lam=1e-3, seed=0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    r1, r2 = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    W = r1.normal(size=(Xtr.shape[1], M)) / np.sqrt(Xtr.shape[1])
    b = r2.uniform(0, 2 * np.pi, M)
    Phi = lambda X: np.cos((X - mu) / sd @ W + b) * np.sqrt(2.0 / M)
    A, Bq = Phi(Xtr), Phi(Xq)
    Wout = np.linalg.solve(A.T @ A + lam * np.eye(M), A.T @ Ytr)
    return Bq @ Wout

def knn(Xtr, Ytr, Xq, k=3):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Ymu, Ysd = Ytr.mean(0), Ytr.std(0) + 1e-9
    d = (((Xq[:, None, :] - mu) / sd - (Xtr[None, :, :] - mu) / sd) ** 2).sum(-1)
    nn = np.argsort(d, axis=1)[:, :k]
    return (Ytr[nn] / Ysd).mean(1) * Ysd + Ymu

def score(P, Ytrue):
    Pn = P / (np.abs(P).max(axis=1, keepdims=True) + 1e-12)
    Tn = Ytrue / (np.abs(Ytrue).max(axis=1, keepdims=True) + 1e-12)
    corr = []
    for p, t in zip(Pn, Tn):
        corr.append(0.0 if (p.std() < 1e-12 or t.std() < 1e-12) else np.corrcoef(p, t)[0, 1])
    return float(np.mean(corr)), float(np.sqrt(((Pn - Tn) ** 2).mean()))

sizes = [n for n in (16, 24, 32, 48, 64, 80) if n <= len(pool)]
print()
print(f"{'N':>4} |   база    |   RFF     |   kNN")
base_P = np.tile(Y[pool].mean(0), (len(Xte), 1))
cb, eb = score(base_P, Yte)
hist = []
for n in sizes:
    sub = rng.choice(pool, size=n, replace=False)
    Xtr, Ytr = G[sub], Y[sub]
    c1, e1 = score(rff(Xtr, Ytr, Xte), Yte)
    c2, e2 = score(knn(Xtr, Ytr, Xte), Yte)
    hist.append((n, e1, e2))
    print(f"{n:>4} | {cb:.3f}/{eb:.3f} | {c1:.3f}/{e1:.3f} | {c2:.3f}/{e2:.3f}")

Ns = np.array([h[0] for h in hist], float)
rff_e = np.array([h[1] for h in hist])
knn_e = np.array([h[2] for h in hist])
def fit(e):
    a = np.poly1d(np.polyfit(1.0 / Ns, e, 1))
    return lambda n: max(a(1.0 / n), 0.0)
fr, fk = fit(rff_e), fit(knn_e)
print(f"\nэкстраполяция на N=500: RFF ош ~ {fr(500):.3f}, kNN ош ~ {fk(500):.3f}")
