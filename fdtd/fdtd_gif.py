import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm

N, dx = 300, 0.05e-3
c0, mu0, eps0 = 299_792_458.0, 4*np.pi*1e-7, 8.8541878128e-12
dt, n_steps = 0.7*dx/c0, 700
eps_r = np.ones((N, N))

X, Y = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
wire = np.hypot(X - N//2, Y - N//2)*dx <= 0.25e-3

Ez = np.zeros((N, N)); Hx = np.zeros((N, N-1)); Hy = np.zeros((N-1, N))
src_x, src_half, tau, t0 = 60, 4, 60*dt, 180*dt
cfl = c0*dt/dx
k1 = (cfl - 1)/(1 + cfl)   # канонический Мур, 1-й порядок

norm = SymLogNorm(linthresh=0.05, linscale=1.0, vmin=-1.0, vmax=1.0, base=10)
frames = []
for t in range(n_steps):
    Hx -= dt/mu0 * (Ez[:, 1:] - Ez[:, :-1])/dx
    Hy += dt/mu0 * (Ez[1:, :] - Ez[:-1, :])/dx
    dHy = (Hy[1:N-1, 1:N-1] - Hy[0:N-2, 1:N-1])/dx
    dHx = (Hx[1:N-1, 1:N-1] - Hx[1:N-1, 0:N-2])/dx
    Ez[1:N-1, 1:N-1] += dt/eps0/eps_r[1:N-1, 1:N-1] * (dHy - dHx)
    Ez[wire] = 0.0
    Ez_prev = Ez.copy()
    Ez[0, :]  = Ez_prev[1, :]  + k1*(Ez[1, :]  - Ez_prev[0, :])
    Ez[-1, :] = Ez_prev[-2, :] + k1*(Ez[-2, :] - Ez_prev[-1, :])
    Ez[:, 0]  = Ez_prev[:, 1]  + k1*(Ez[:, 1]  - Ez_prev[:, 0])
    Ez[:, -1] = Ez_prev[:, -2] + k1*(Ez[:, -2] - Ez_prev[:, -1])
    Ez[src_x, N//2-src_half:N//2+src_half] += np.exp(-((t*dt - t0)/tau)**2)

    if t % 10 == 0:
        fig = plt.figure(figsize=(4.6, 4.2), dpi=140)
        plt.imshow(Ez.T, cmap='RdBu_r', norm=norm, origin='lower')
        plt.colorbar(label='Ez, V/m (log)', fraction=0.046)
        plt.title('step %d' % t, fontsize=11)
        plt.xticks([]); plt.yticks([])
        fig.tight_layout(); fig.canvas.draw()
        rgba = np.asarray(fig.canvas.renderer.buffer_rgba())
        img = Image.frombytes('RGBA', fig.canvas.get_width_height(), rgba.tobytes()).convert('RGB')
        frames.append(img.quantize(colors=256, dither=Image.Dither.NONE))
        plt.close(fig)
    if t % 100 == 0:
        print('step', t)

frames[0].save('fdtd_anim_v2.gif', save_all=True, append_images=frames[1:],
               duration=80, loop=0, optimize=False)
print('saved fdtd_anim_v2.gif')
