import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

N, dx = 512, 0.4
x = (np.arange(N)-N//2)*dx
X, Y = np.meshgrid(x, x, indexing='ij')
kx = 2*np.pi*np.fft.fftfreq(N, d=dx)
KX, KY = np.meshgrid(kx, kx, indexing='ij')
dt = 0.02
p0, sig, x0 = 4.0, 6.0, -60.0
lam = 2*np.pi/p0
L_scr = 70.0
V0, w_cells = 16.0, 16          # толстая стенка: 6.4 ед., kappa=4

hK = np.exp(-0.5j*(KX**2+KY**2)*dt)
jy = np.arange(N) - N//2
slit_y = (np.abs(jy*dx) >= 2.4) & (np.abs(jy*dx) <= 3.6)   # ячейки 2.4/2.8/3.2
print('slit cells (y):', jy[slit_y]*dx)
slit2d = np.zeros((N, N), bool); slit2d[:, slit_y] = True
wall1d = np.abs(X) <= w_cells*dx/2
V = np.where(wall1d & ~slit2d, V0, 0.0)
hV = np.exp(-0.5j*V*dt)

g = (np.maximum(0, np.abs(X)-90)/8)**2
g = np.maximum(g, 4*(np.maximum(0, np.abs(Y)-90)/8)**2)
Dg = np.exp(-g*dt)
dmp = g > 0
Rm = dmp & (X > 2); Lm = dmp & (X < -2)

psi = np.exp(-(X-x0)**2/(4*sig**2) - Y**2/(4*sig**2) + 1j*p0*X)
psi /= np.sqrt((np.abs(psi)**2).sum()*dx*dx)

scr_x = int(round(L_scr/dx)) + N//2
S = np.zeros(N); T = R = 0.0; Wl = 0.0; snap = None
n_steps = int(round(45.0/dt))
want = {0.0, 15.0, 22.0, 30.0, 38.0, 45.0}
frames = []
for t in range(n_steps+1):
    tt = round(t*dt, 6)
    S += np.abs(psi[scr_x])**2 * dt
    pb = np.abs(psi)**2
    psi = hV*psi
    psi = np.fft.ifft2(hK*np.fft.fft2(psi))
    psi = hV*psi
    psi *= Dg
    ab = pb - np.abs(psi)**2
    T += ab[Rm].sum()*dx*dx
    R += ab[Lm].sum()*dx*dx
    psi[wall1d] = 0.0                # страховка: внутри стенки нуль
    if abs(tt - 33.0) < 1e-9: snap = np.abs(psi[scr_x]).copy()
    if tt in want:
        pr = np.abs(psi)**2
        img = np.sqrt(pr/np.maximum(pr.max(), 1e-30))
        fig = plt.figure(figsize=(4.6, 4.2), dpi=120)
        plt.imshow(img.T, cmap='magma', origin='lower',
                   extent=[x[0], x[-1], x[0], x[-1]], vmin=0, vmax=1)
        plt.axvline(0, color='c', lw=0.7)
        plt.axvline(L_scr, color='w', ls='--', lw=0.7)
        plt.title('t = %.0f' % tt, fontsize=10)
        plt.xlabel('x'); plt.ylabel('y')
        fig.tight_layout(); fig.canvas.draw()
        rgba = np.asarray(fig.canvas.renderer.buffer_rgba())
        im = Image.frombytes('RGBA', fig.canvas.get_width_height(),
                             rgba.tobytes()).convert('RGB')
        frames.append(im.quantize(colors=256, dither=Image.Dither.NONE))
        plt.close(fig)
    if t % 375 == 0:
        nn = (np.abs(psi)**2).sum()*dx*dx
        print('t=%5.1f  norm=%.4f  T=%.4f  R=%.4f' % (tt, nn, T, R))

nn = (np.abs(psi)**2).sum()*dx*dx
print('итог: T=%.4f  R=%.4f  wall_ate=%.4f  norm=%.4f' % (T, R, 1.0-T-R-nn, nn))
Sn = S/S.max()
print('симметрия S: %.5f' % np.abs(Sn - Sn[::-1]).max())

def scan(p):
    p = p/p.max(); out = []
    w = np.copy(p)
    while True:
        i = int(np.argmax(w))
        if w[i] < 0.05: break
        out.append((i, w[i])); w[max(0,i-6):i+7] = 0
    return out

print('экран (пики):')
for i, h in scan(Sn):
    print('  y=%7.2f  h=%.3f' % (x[i], h))
sin_t = x/np.sqrt(x**2 + L_scr**2)
beta  = np.pi*1.2*sin_t/lam
alpha = np.pi*6.0*sin_t/lam
fr = (np.sin(beta)/np.where(np.abs(beta)<1e-9,1.0,beta))**2*np.cos(alpha)**2
fr /= fr.max()
print('теория: y=0 h=1.00; y=19.0 h=%.2f; y=43.0 h=%.2f' %
      (fr[int(round(19.0/dx))+N//2], fr[int(round(43.0/dx))+N//2]))
frames[0].save('qm_2slit5.gif', save_all=True, append_images=frames[1:],
               duration=150, loop=0, optimize=False)
print('saved qm_2slit5.gif')
