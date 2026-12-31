import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import math

H = np.array([[1, 1], [1, -1]])/np.sqrt(2)
L = 1025
xs = np.arange(L) - L//2

def qw(n_steps, record=()):
    up = np.zeros(L, complex); dn = np.zeros(L, complex)
    up[L//2] = 1/np.sqrt(2); dn[L//2] = 1j/np.sqrt(2)   # симметричный старт
    var = []; snaps = {}
    for t in range(1, n_steps+1):
        u, d = H[0,0]*up + H[0,1]*dn, H[1,0]*up + H[1,1]*dn
        nu = np.zeros(L, complex); nd = np.zeros(L, complex)
        nu[1:] = u[:-1]; nd[:-1] = d[1:]
        up, dn = nu, nd
        prob = np.abs(up)**2 + np.abs(dn)**2
        var.append((prob*xs**2).sum() - (prob*xs).sum()**2)
        if t in record:
            snaps[t] = prob.copy()
    return np.array(var), snaps

def cdist(n):
    p = np.zeros(n+1); p[0] = 1.0
    for j in range(n):
        p[j+1] = p[j]*(n-j)/(j+1)
    p /= p.sum()
    return p, 2*np.arange(n+1) - n

def cwvar(n):
    p, X = cdist(n)
    return (p*X**2).sum() - (p*X).sum()**2

vq, qsnaps = qw(100, record=range(0, 101, 10))

print('   n    Var_q      Var_q/n^2   Var_c')
for t in (10, 30, 50, 100):
    print('%4d  %9.3f   %.5f    %6.1f' % (t, vq[t-1], vq[t-1]/t**2, cwvar(t)))
print('norm check: %.10f' % qsnaps[100].sum())

frames = []
for t in sorted(qsnaps):
    if t == 0:
        continue
    p, X = cdist(t)
    full = np.zeros(L); full[L//2 + X] = p
    fig = plt.figure(figsize=(4.8, 3.2), dpi=120)
    plt.plot(xs, qsnaps[t], lw=1.0, label='квант')
    plt.plot(xs, full, lw=1.0, label='классика')
    plt.title('шаг %d' % t, fontsize=10)
    plt.xlim(-150, 150); plt.ylim(0, 0.75)
    plt.xticks([]); plt.yticks([])
    plt.legend(fontsize=8)
    fig.tight_layout(); fig.canvas.draw()
    rgba = np.asarray(fig.canvas.renderer.buffer_rgba())
    img = Image.frombytes('RGBA', fig.canvas.get_width_height(), rgba.tobytes()).convert('RGB')
    frames.append(img.quantize(colors=256, dither=Image.Dither.NONE))
    plt.close(fig)

frames[0].save('qw_walk.gif', save_all=True, append_images=frames[1:],
               duration=120, loop=0, optimize=False)
print('saved qw_walk.gif')
