import numpy as np

def run(w_phys, lam_phys=4.0, dx=0.5, nx=260, ny=240, xw=100, yc=120,
        steps=3200, S=0.5, wall_t=16):
    w, dt = w_phys/dx, S
    omega = 2*np.pi/(lam_phys/dx)*dt
    Ez = np.zeros((nx, ny)); Hx = np.zeros((nx, ny)); Hy = np.zeros((nx, ny))
    j = np.arange(ny)
    op = np.clip(np.minimum(j+0.5, yc+w/2) - np.maximum(j-0.5, yc-w/2), 0, 1)
    sp = np.ones((nx, ny)); n = 16
    for i in range(n):
        g = np.exp(-3.0*((n-i)/n)**2); sp[i, :] *= g; sp[nx-1-i, :] *= g
    for q in range(n):
        g = np.exp(-3.0*((n-q)/n)**2); sp[:, q] *= g; sp[:, ny-1-q] *= g
    per = (lam_phys/dx)/dt; n_rec = int(round(2*per)); rec0 = steps-n_rec
    xin = xw+wall_t//2
    buf = np.zeros((n_rec, ny))
    for t in range(steps):
        Hx[:, :-1] -= dt*(Ez[:, 1:]-Ez[:, :-1])
        Hy[:-1, :] += dt*(Ez[1:, :]-Ez[:-1, :])
        Ez[1:-1, 1:-1] += dt*((Hy[1:-1, 1:-1]-Hy[:-2, 1:-1]) - (Hx[1:-1, 1:-1]-Hx[1:-1, :-2]))
        Ez *= sp
        Ez[xw:xw+wall_t, :] *= op
        Ez[14, :] += np.sin(omega*t)
        if t >= rec0: buf[t-rec0] = Ez[xin, :]
    A = (2/n_rec)*(buf*np.exp(-1j*omega*np.arange(n_rec))[:, None]).sum(0)
    return A, w

for w_phys in (3.6, 2.4):
    dx = 0.5 if w_phys > 3 else 0.25
    A, w = run(w_phys, dx=dx, nx=380, ny=280, xw=150, yc=140, steps=1600, wall_t=12)
    c = 140
    lo, hi = int(np.floor(c - w/2)), int(np.ceil(c + w/2))
    idx = np.arange(lo, hi+1)
    u = np.abs(A[idx]); u = u/u.max()
    yp = (idx - c)*dx
    theo = np.abs(np.cos(np.pi*yp/w_phys))
    corr = np.corrcoef(u, theo)[0, 1]
    ok = corr > 0.9
    print(f"w={w_phys} (dx={dx}, щель {w:.1f} кл): корр. с cos(pi*y'/w) = {corr:.3f} | "
          f"{'ПОДТВЕРЖДЕНО' if ok else 'НЕ СХОДИТСЯ'}")
    print("  профиль: " + " ".join(f"{v:.2f}" for v in u))
