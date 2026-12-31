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
dt = 0.02; V0 = 16.0
lam = 2*np.pi/4.0; L_scr = 70.0

hK = np.exp(-0.5j*(KX**2+KY**2)*dt).astype(np.complex64)
jy = np.arange(N)-N//2
slit_y = (np.abs(jy*dx) >= 2.4) & (np.abs(jy*dx) <= 3.6)   # 4 ячейки: апертура 1.6
print('slit cells (y):', jy[slit_y]*dx)
slit2d = np.zeros((N, N), bool); slit2d[:, slit_y] = True
wall1d = np.abs(X) <= 3.2
V = np.where(wall1d & ~slit2d, V0, 0.0).astype(np.float32)
hV = np.exp(-0.5j*V*dt).astype(np.complex64)
g = (np.maximum(0, np.abs(X)-90)/8)**2
g = np.maximum(g, 4*(np.maximum(0, np.abs(Y)-90)/8)**2).astype(np.float32)
Dg = np.exp(-g*dt).astype(np.complex64)
dmp = g > 0
Rm = dmp & (X < -2); Tm = dmp & (X > 2); Um = dmp & (np.abs(X) <= 2)

psi = np.exp(-(X+60.0)**2/(4*36.0) - Y**2/(4*36.0) + 1j*4.0*X).astype(np.complex64)
psi /= np.sqrt((np.abs(psi)**2).sum()*dx*dx)

scr_x = int(round(L_scr/dx)) + N//2
S = np.zeros(N); T = R = U = 0.0
for t in range(2251):
    tt = round(t*dt, 6)
    S += np.abs(psi[scr_x])**2 * dt
    psi = hV*psi
    psi = np.fft.ifft2(hK*np.fft.fft2(psi))
    psi = hV*psi
    p1 = np.abs(psi)**2          # прямо перед демпфированием
    psi *= Dg
    ab = p1 - np.abs(psi)**2     # >= 0 всегда
    T += ab[Tm].sum()*dx*dx; R += ab[Rm].sum()*dx*dx; U += ab[Um].sum()*dx*dx
    if t % 375 == 0:
        nn = (np.abs(psi)**2).sum()*dx*dx
        print('t=%5.1f norm=%.4f T=%.4f R=%.4f U=%.4f' % (tt, nn, T, R, U))
    if tt in (0.0, 15.0, 22.0, 30.0, 38.0, 45.0):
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
        if tt == 0.0: frames = [im.quantize(colors=256, dither=Image.Dither.NONE)]
        else: frames.append(im.quantize(colors=256, dither=Image.Dither.NONE))
        plt.close(fig)

nn = (np.abs(psi)**2).sum()*dx*dx
print('ИТОГ: T=%.4f R=%.4f U=%.4f norm=%.4f сумма=%.4f' % (T, R, U, nn, T+R+U+nn))
Sn = S/S.max()
print('симметрия S: %.5f' % np.abs(Sn - Sn[::-1]).max())

def scan(p, thr=0.05):
    p = p/p.max(); out = []
    w = np.copy(p)
    while True:
        i = int(np.argmax(w))
        if w[i] < thr: break
        out.append((i, w[i])); w[max(0,i-6):i+7] = 0
    return out

print('экран (пики):')
for i, h in scan(Sn):
    print('  y=%7.2f  h=%.3f' % (x[i], h))
sin_t = x/np.sqrt(x**2 + L_scr**2)
beta  = np.pi*1.6*sin_t/lam          # апертура 1.6 — по фактической маске
alpha = np.pi*6.0*sin_t/lam
fr = (np.sin(beta)/np.where(np.abs(beta)<1e-9,1.0,beta))**2*np.cos(alpha)**2
fr /= fr.max()
print('теория w=1.6: y=19 h=%.2f; y=43 h=%.2f' %
      (fr[int(round(19.0/dx))+N//2], fr[int(round(43.0/dx))+N//2]))
frames[0].save('qm_2slit6.gif', save_all=True, append_images=frames[1:],
               duration=150, loop=0, optimize=False)
print('saved qm_2slit6.gif')
