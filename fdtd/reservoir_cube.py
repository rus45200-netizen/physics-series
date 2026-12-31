#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reservoir_cube.py — 100 коробок и одна гадалка
Куб Фарадея, серия "резервуар": FDTD собирает датасет (геометрия -> отклик),
сверху три readout-гадалки соревнуются на невиданных коробках:
  1) линейная на квадратичных признаках (базовый)
  2) резервуар RFF: случайная нелинейная проекция + ridge
  3) kNN: спросить k ближайших соседей
Запуск:  python reservoir_cube.py [N]   (N — число коробок, по умолчанию 96)
Датасет сохраняется в data_cube.npy, повторный запуск продолжит с места остановки.
"""
import numpy as np, sys, os, time

LAM0, DX = 4.0, 0.5

def fdtd_response(w1, w2, g):
    """Прогон двухщелевой стенки, ответ = профиль |A(y)| из 12 точек."""
    nx, ny, yc, xw, wall_t, steps, S, probe_off = 180, 140, 70, 90, 8, 1200, 0.5, 24
    dt = S
    omega = 2*np.pi/(LAM0/DX)*dt
    Ez = np.zeros((nx,ny)); Hx=np.zeros((nx,ny)); Hy=np.zeros((nx,ny))
    j = np.arange(ny)
    span = (w1+g+w2)/DX
    a1 = yc - span/2; b1 = a1 + w1/DX
    b2 = yc + span/2; a2 = b2 - w2/DX
    def overlap(a,b):
        return np.clip(np.minimum(j+0.5,b)-np.maximum(j-0.5,a),0,1)
    op = np.maximum(overlap(a1,b1), overlap(a2,b2))
    sp = np.ones((nx,ny)); n=12
    for i in range(n):
        gg=np.exp(-3.0*((n-i)/n)**2); sp[i,:]*=gg; sp[nx-1-i,:]*=gg
    for q in range(n):
        gg=np.exp(-3.0*((n-q)/n)**2); sp[:,q]*=gg; sp[:,ny-1-q]*=gg
    per=(LAM0/DX)/dt; n_rec=int(round(2*per)); rec0=steps-n_rec
    xp = xw+wall_t+probe_off
    buf=np.zeros((n_rec,ny))
    for t in range(steps):
        Hx[:,:-1]-=dt*(Ez[:,1:]-Ez[:,:-1])
        Hy[:-1,:]+=dt*(Ez[1:,:]-Ez[:-1,:])
        Ez[1:-1,1:-1]+=dt*((Hy[1:-1,1:-1]-Hy[:-2,1:-1])-(Hx[1:-1,1:-1]-Hx[1:-1,:-2]))
        Ez*=sp
        Ez[xw:xw+wall_t,:]*=op[None,:]     # гасим МЕТАЛЛ (ловушка №31)
        Ez[14,:]+=np.sin(omega*t)
        if t>=rec0: buf[t-rec0]=Ez[xp,:]
    A=(2/n_rec)*(buf*np.exp(-1j*omega*np.arange(n_rec))[:,None]).sum(0)
    idx = np.round(yc + np.linspace(-12,12,12)).astype(int)
    u = np.abs(A[idx])
    return u/u.max() if u.max()>0 else u

def main(N=96, ntest=None):
    if ntest is None: ntest = max(4, N//6)
    rng = np.random.default_rng(2027)
    geoms=[]
    while len(geoms)<N:
        w1=rng.uniform(1.2,4.0); w2=rng.uniform(1.2,4.0); g=rng.uniform(1.0,6.0)
        if (w1+w2+g)/DX < 60: geoms.append((w1,w2,g))
    geoms=np.array(geoms)

    # --- датасет с контрольной точкой ---
    Y = np.zeros((N,12))
    if os.path.exists("cube_geoms.npy"):
        g0, y0 = np.load("cube_geoms.npy"), np.load("cube_Y.npy")
        if len(g0)==N:
            geoms, Y[:len(y0)] = g0, y0
            print(f"продолжаем: уже есть {len(y0)} коробок")
    t0=time.time()
    start = int(np.sum(Y.any(axis=1))) if Y[0].any() else 0
    done = int((Y.any(axis=1)).sum())
    for k in range(done, N):
        Y[k] = fdtd_response(*geoms[k])
        if (k+1) % 5 == 0 or k==N-1:
            print(f"  коробка {k+1}/{N}  ({time.time()-t0:.0f} с)")
            np.save("cube_geoms.npy", geoms); np.save("cube_Y.npy", Y[:k+1])
    np.save("cube_geoms.npy", geoms); np.save("cube_Y.npy", Y)
    print(f"датасет готов: {N} коробок за {time.time()-t0:.0f} с")

    # --- три гадалки ---
    X3s = (geoms - geoms.mean(0)) / geoms.std(0)
    rng2 = np.random.default_rng(7)
    perm = rng2.permutation(N); tr, te = perm[:-ntest], perm[-ntest:]
    Ytr, Yte = Y[tr], Y[te]

    def stats(pred):
        corr=[np.corrcoef(pred[i],Yte[i])[0,1] if Yte[i].std()>1e-9 and pred[i].std()>1e-9 else 0.0 for i in range(ntest)]
        err =[np.linalg.norm(pred[i]-Yte[i])/max(np.linalg.norm(Yte[i]),1e-9) for i in range(ntest)]
        return np.mean(corr), np.mean(err)

    def quad(p):
        w1,w2,g = p
        return np.array([1.0,w1,w2,g,w1*w1,w2*w2,g*g,w1*w2,w1*g,w2*g])
    Xq = np.array([quad(p) for p in geoms])
    qmu, qsd = Xq.mean(0), Xq.std(0); qsd[qsd==0]=1
    Xqs = (Xq - qmu) / qsd
    lam=1e-2
    b1_ = np.linalg.solve(Xqs[tr].T@Xqs[tr]+lam*np.eye(10), Xqs[tr].T@Ytr)
    c1,e1 = stats(Xqs[te]@b1_)

    M, gamma, lam_r = 128, 1.0, 3e-3
    rng3 = np.random.default_rng(42)
    Wr = rng3.normal(0, gamma, (M,3)); br = rng3.uniform(0, 2*np.pi, M)
    Z = np.concatenate([np.sin(X3s@Wr.T+br), np.cos(X3s@Wr.T+br)]) / np.sqrt(M)
    b2_ = np.linalg.solve(Z[tr].T@Z[tr]+lam_r*np.eye(Z.shape[1]), Z[tr].T@Ytr)
    c2,e2 = stats(Z[te]@b2_)

    k=3; preds=[]
    for x in X3s[te]:
        d = np.linalg.norm(X3s[tr]-x, axis=1)
        preds.append(Ytr[np.argsort(d)[:k]].mean(0))
    c3,e3 = stats(np.array(preds))

    cb, eb = stats(np.tile(Ytr.mean(0),(ntest,1)))
    print()
    print("=== ГАДАЛКИ НА НЕВИДАННЫХ КОРОБКАХ (%d шт) ===" % ntest)
    print(f"  база (средний профиль)      корр {cb:.3f}  ош {eb:.3f}")
    print(f"  1) линейная (квадр. призн.) корр {c1:.3f}  ош {e1:.3f}")
    print(f"  2) резервуар RFF M={M}      корр {c2:.3f}  ош {e2:.3f}")
    print(f"  3) kNN k={k}                корр {c3:.3f}  ош {e3:.3f}")
    errs = [e if np.isfinite(e) else 1e9 for e in (e1,e2,e3)]
    best = int(np.argmin(errs))
    print(f"  победитель: {[1,2,3][best]}  | база-ошибка {eb:.3f} -> {errs[best]:.3f}")

    # демонстрация: истина vs прогноз лучшей гадалки
    print()
    print("Пример (тестовая коробка):")
    p = geoms[te[0]]
    p3s = (p - geoms.mean(0)) / geoms.std(0)
    if best==1: u = Xqs[te[0]]@b1_
    elif best==2: u = Z[te[0]]@b2_
    else:
        d = np.linalg.norm(X3s[tr]-p3s, axis=1); u = Ytr[np.argsort(d)[:k]].mean(0)
    print(f"  w1={p[0]:.1f} w2={p[1]:.1f} g={p[2]:.1f}")
    print("  истина:  " + " ".join(f"{v:.2f}" for v in Yte[0]))
    print("  прогноз: " + " ".join(f"{v:.2f}" for v in np.clip(u,0,None)))
    print()
    print(f"Протокол: N={N}, экзамен {ntest} коробок | лучший readout {[1,2,3][best]}: "
          f"корр {max(c1,c2,c3):.3f}, ош {errs[best]:.3f} против базы {eb:.3f}")

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv)>1 else 96
    main(N)
