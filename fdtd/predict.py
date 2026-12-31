# predict.py — стоячая гадалка: обучается и предсказывает по запросу
#так: python3 predict.py w1 w2 g   (например: python3 predict.py 1.4 1.1 0.8)
import sys, os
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

idx = np.random.default_rng(7).permutation(G.shape[0])
Xtr = G[idx[16:]]

def phys(X):
    w1, w2, g = X[:, 0], X[:, 1], X[:, 2]
    F = np.column_stack([w1, w2, g, w1 + w2, w1 * w2,
                         g / (w1 + w2), np.abs(w1 - w2)])
    return (F - F.mean(0)) / (F.std(0) + 1e-9)

Ftr = phys(Xtr)

def rff(Xtr_, Ytr_, Xq, M=256, lam=1e-1, seed=0):
    r1, r2 = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    W = r1.normal(size=(Xtr_.shape[1], M)) / np.sqrt(Xtr_.shape[1])
    b = r2.uniform(0, 2 * np.pi, M)
    Phi = lambda A: np.cos(A @ W + b) * np.sqrt(2.0 / M)
    A, B = Phi(Xtr_), Phi(Xq)
    Wout = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Ytr_)
    return B @ Wout

if len(sys.argv) == 4:
    q = np.array([[float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])]])
    P = rff(Ftr, Y[idx[16:]], phys(q), seed=0)[0]
    print(f"коробка: w1={q[0,0]}, w2={q[0,1]}, g={q[0,2]}")
    print(f"предсказанные амплитуды профиля (12 точек):")
    for i in range(0, len(P), 8):
        print("  " + "  ".join(f"{v:+.3f}" for v in P[i:i+8]))
else:
    print("так: python3 predict.py w1 w2 g")
