# ensemble.py — две гадалки голосуют: среднее лучше каждой?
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
print(f"датасет: {G.shape[0]} коробок")

idx = np.random.default_rng(7).permutation(G.shape[0])
Xte, Yte = G[idx[:16]], Y[idx[:16]]
pool = idx[16:]
Xtr = G[pool]

def phys(X):
    w1, w2, g = X[:, 0], X[:, 1], X[:, 2]
    F = np.column_stack([w1, w2, g, w1 + w2, w1 * w2,
                         g / (w1 + w2), np.abs(w1 - w2)])
    return (F - F.mean(0)) / (F.std(0) + 1e-9)

Ftr, Fte = phys(Xtr), phys(Xte)
Btr, Bte = (Xtr - Xtr.mean(0)) / (Xtr.std(0) + 1e-9), (Xte - Xtr.mean(0)) / (Xtr.std(0) + 1e-9)

def rff(Xtr_, Ytr_, Xq, M=256, lam=1e-1, seed=0):
    r1, r2 = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    W = r1.normal(size=(Xtr_.shape[1], M)) / np.sqrt(Xtr_.shape[1])
    b = r2.uniform(0, 2 * np.pi, M)
    Phi = lambda A: np.cos(A @ W + b) * np.sqrt(2.0 / M)
    A, B = Phi(Xtr_), Phi(Xq)
    Wout = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Ytr_)
    return B @ Wout

def knn(Xtr_, Ytr_, Xq, k=3):
    Ymu, Ysd = Ytr_.mean(0), Ytr_.std(0) + 1e-9
    d = ((Xq[:, None, :] - Xtr_[None, :, :]) ** 2).sum(-1)
    nn = np.argsort(d, axis=1)[:, :k]
    return (Ytr_[nn] / Ysd).mean(1) * Ysd + Ymu

def score(P, Ytrue):
    Pn = P / (np.abs(P).max(axis=1, keepdims=True) + 1e-12)
    Tn = Ytrue / (np.abs(Ytrue).max(axis=1, keepdims=True) + 1e-12)
    corr = []
    for p, t in zip(Pn, Tn):
        corr.append(0.0 if (p.std() < 1e-12 or t.std() < 1e-12)
                    else np.corrcoef(p, t)[0, 1])
    return float(np.mean(corr)), float(np.sqrt(((Pn - Tn) ** 2).mean()))

# три сида RFF для устойчивости, kNN базовый (лучший вариант соседей)
P_rff = np.mean([rff(Ftr, Y[pool], Fte, seed=s) for s in range(5)], axis=0)
P_knn = knn(Btr, Y[pool], Bte)

print(f"\n{'состав':<34} | корр  | ошибка")
for name, P in [
    ("RFF phys (5 сидов)", P_rff),
    ("kNN base k=3", P_knn),
    ("ансамбль 50/50", (P_rff + P_knn) / 2),
    ("ансамбль 70/30", 0.7 * P_rff + 0.3 * P_knn),
]:
    c, e = score(P, Yte)
    print(f"{name:<34} | {c:.3f} | {e:.3f}")
