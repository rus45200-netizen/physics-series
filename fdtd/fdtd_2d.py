import numpy as np

# ---------- 1. Параметры ----------
N   = 300            # сетка N x N
dx  = 0.05e-3        # шаг сетки, м
c0, mu0, eps0 = 299_792_458.0, 4*np.pi*1e-7, 8.8541878128e-12
dt  = 0.7*dx/c0      # запас Куранта
n_steps = 700

eps_r = np.ones((N, N))       # свойства среды
sigma = np.zeros((N, N))      # проводимость (0 = вакуум)

# ---------- 2. Маска проволоки: цилиндр r = 0,25 мм, ось вдоль Z ----------
X, Y = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
r = np.hypot(X - N//2, Y - N//2)*dx
wire = r <= 0.25e-3

# ---------- 3. Массивы (схема Йи, TM) ----------
Ez = np.zeros((N, N))
Hx = np.zeros((N, N-1))
Hy = np.zeros((N-1, N))

# ---------- 4. Источник: гауссов импульс (мягкий) ----------
src_x, src_half = 60, 4
tau, t0 = 60*dt, 180*dt

# ---------- 5. Границы Мура, 1-й порядок ----------
cfl = c0*dt/dx
k1 = (cfl - 1)/(1 + cfl)

# ---------- 6. Кадры ----------
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAVE_PLOT = True
except ImportError:
    HAVE_PLOT = False
frames, SNAP = [], (150, 300, 450, 600)

for t in range(n_steps):
    # --- H из E; знаки по Йи: Hx -= dEz/dy, Hy += dEz/dx ---
    Hx -= dt/mu0 * (Ez[:, 1:] - Ez[:, :-1])/dx
    Hy += dt/mu0 * (Ez[1:, :] - Ez[:-1, :])/dx

    # --- E из H + проводимость; срезы с одинаковой формой ---
    Ez_prev = Ez.copy()
    dHy = (Hy[1:N-1, 1:N-1] - Hy[0:N-2, 1:N-1])/dx
    dHx = (Hx[1:N-1, 1:N-1] - Hx[1:N-1, 0:N-2])/dx
    Ez[1:N-1, 1:N-1] += dt/eps0/eps_r[1:N-1, 1:N-1] * (dHy - dHx)
    Ez[1:N-1, 1:N-1] -= dt*sigma[1:N-1, 1:N-1]/eps0/eps_r[1:N-1, 1:N-1] * Ez[1:N-1, 1:N-1]

    # --- маска проволоки: Ez касателен -> обнуляем ---
    Ez[wire] = 0.0

    # --- границы Мура: со СТАРЫМИ значениями (Ez_prev) ---
    Ez[0, :]  = Ez_prev[1, :]  + k1*(Ez[1, :]  - Ez_prev[0, :])
    Ez[-1, :] = Ez_prev[-2, :] + k1*(Ez[-2, :] - Ez_prev[-1, :])
    Ez[:, 0]  = Ez_prev[:, 1]  + k1*(Ez[:, 1]  - Ez_prev[:, 0])
    Ez[:, -1] = Ez_prev[:, -2] + k1*(Ez[:, -2] - Ez_prev[:, -1])

    # --- источник ---
    Ez[src_x, N//2-src_half : N//2+src_half] += np.exp(-((t*dt - t0)/tau)**2)

    if HAVE_PLOT and t in SNAP:
        frames.append((t, Ez.copy()))

print("done, HAVE_PLOT =", HAVE_PLOT)
if HAVE_PLOT:
    for i, (tt, E) in enumerate(frames):
        plt.figure(figsize=(6, 5))
        vmax = np.abs(E).max() or 1
        plt.imshow(E.T, cmap='RdBu_r', vmin=-vmax, vmax=vmax, origin='lower')
        plt.colorbar(label='Ez, V/m')
        plt.title('step %d' % tt)
        plt.tight_layout()
        plt.savefig('fdtd_frame_%d.png' % i, dpi=120)
        plt.close()
    print("frames saved: fdtd_frame_0..3.png")
