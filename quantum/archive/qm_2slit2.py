import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# --- сетка и параметры ---
N, dx = 512, 0.4                  # область +-102 ед.
x = (np.arange(N) - N//2)*dx
X, Y = np.meshgrid(x, x, indexing='ij')
kx = 2*np.pi*np.fft.fftfreq(N, d=dx)
KX, KY = np.meshgrid(kx, kx, indexing='ij')
dt = 0.02
p0, sig, x0 = 4.0, 6.0, -60.0     # E=8, lambda=1.571
lam = 2*np.pi/p0
d_s, w_s = 6.0, 1.2               # щели: разнос 6, ширина 1.2
L_scr = 70.0                      # экран на x=70
V0 = 400.0                        # непрозрачная стенка

hK = np.exp(-0.5j*(KX**2+KY**2)*dt).astype(np.complex64)
wall = np.abs(X) <= dx/2
slit = np.abs(np.abs(Y)-3.0) <= 0.6
V = np.where(wall & ~slit, V0, 0.0)
hV = np.exp(-0.5j*V*dt).astype(np.complex64)
g = (np.maximum(0, np.abs(X)-90)/8)**2
g = np.maximum(g, 4*(np.maximum(0, np.abs(Y)-90)/8)**2)
Dg = np.exp(-g*dt).astype(np.complex64)
dmp = g > 0
Rm = dmp & (X > 2); Lm = dmp & (X < -2)

psi = np.exp(-(X-x0)**2/(4*sig**2) - Y**2/(4*sig**2) + 1j*p0*X).astype(np.complex64)
psi /= np.sqrt((np.abs(psi)**2).sum()*dx*dx)

scr_x = int(round(L_scr/dx)) + N//2
S = np.zeros(N)                   # накопленный поток на экране
T = R = 0.0
n_steps = int(round(45.0/dt))
want = {0.0, 15.0, 22.0, 30.0, 38.0, 45.0}
frames = []
for t in range(n_steps+1):
    tt = round(t*dt, 6)
    S += np.abs(psi[scr_x])**2 * dt
    if t % 5 == 0:
        pb = np.abs(psi)**2
    psi = hV*psi
    psi = np.fft.ifft2(hK*np.fft.fft2(psi))
    psi = hV*psi
    psi *= Dg
    if t % 5 == 4:
        pa = np.abs(psi)**2
        d = pb - pa
        T += d[Rm].sum()*dx*dx*5   # съедено правым демпфером -> прошло
        R += d[Lm].sum()*dx*dx*5   # левым -> отразилось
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

print('T (прошло насквозь) = %.4f' % T)
print('R (отразилось)      = %.4f' % R)
print('T + R               = %.4f' % (T + R))

# --- теория Фраунгофера: sinc^2 (щель) x cos^2 (две щели) ---
Sn = S/S.max()
sin_t = x/np.sqrt(x**2 + L_scr**2)
beta  = np.pi*w_s*sin_t/lam
alpha = np.pi*d_s*sin_t/lam
fr = (np.sin(beta)/np.where(np.abs(beta) < 1e-9, 1.0, beta))**2*np.cos(alpha)**2
fr /= fr.max()
print()
print('  m  теория y   теория h    симул. пик')
for m in (1, 2):
    yth = L_scr*np.tan(np.arcsin(m*lam/d_s))
    i0 = int(round(yth/dx)) + N//2
    w = slice(max(0, i0-25), min(N, i0+25))
    iy = w.start + np.argmax(Sn[w])
    print('  %d   %6.2f     %5.3f      y=%6.2f  h=%.3f' %
          (m, yth, fr[i0], x[iy], Sn[iy]))
ic = N//2
print('  0     0.00     1.000      y=%6.2f  h=%.3f' %
      (x[ic-20:ic+20][np.argmax(Sn[ic-20:ic+20])], Sn[ic-20:ic+20].max()))

frames[0].save('qm_2slit2.gif', save_all=True,
               append_images=frames[1:], duration=150, loop=0, optimize=False)
print('saved qm_2slit2.gif')
