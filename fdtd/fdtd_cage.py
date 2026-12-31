import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm

N, dx = 300, 0.05e-3
c0, mu0, eps0 = 299_792_458.0, 4*np.pi*1e-7, 8.8541878128e-12
Z0 = np.sqrt(mu0/eps0)
dt, n_steps = 0.7*dx/c0, 700
PML, m_ord, R0 = 12, 4, 1e-6
sigma_max = -(m_ord+1)*np.log(R0)/(2*Z0*PML*dx)

idx = np.arange(N, dtype=float)
def prof(pos):
    return sigma_max*np.maximum(np.maximum(PML-pos, pos-(N-1-PML))/PML, 0.0)**m_ord
kx_n2 = np.tile(prof(idx)[:,None],(1,N))
ky_n2 = np.tile(prof(idx)[None,:],(N,1))
kx_h2 = np.tile(prof(idx+0.5)[:,None],(1,N))[:N-1,:]
ky_h2 = np.tile(prof(idx+0.5)[None,:],(N,1))[:,:N-1]
def dc(k2):
    D = np.exp(-k2*dt); C = np.zeros_like(k2); nz = k2 > 1e-300
    C[nz] = (1-D[nz])/k2[nz]; C[~nz] = dt
    return D, C
Dx_n,Cx_n = dc(kx_n2); Dy_n,Cy_n = dc(ky_n2)
Dx_h,Cx_h = dc(kx_h2); Dy_h,Cy_h = dc(ky_h2)

src_x, tau, t0 = 40, 60*dt, 180*dt
probe_in, probe_out = (190,150), (270,150)
x0, x1, y0, y1 = 140, 220, 90, 210
inner = np.zeros((N,N), bool)
inner[x0+3:x1-2, y0+3:y1-2] = True
r_w = 2

def wall_points(a, b, step_c):
    n = max(int(round((b-a)/step_c)), 1)
    return np.linspace(a, b, n+1).astype(int)

def make_cage(step_c):
    cage = np.zeros((N,N), bool)
    xs = wall_points(x0, x1, step_c)
    ys = wall_points(y0, y1, step_c)
    for gx in xs:
        for gy in ys:
            if gx in (x0,x1) or gy in (y0,y1):
                cage[gx-r_w:gx+r_w+1, gy-r_w:gy+r_w+1] = True
    assert all(cage[x0, gy] and cage[x1, gy] for gy in ys)  # обе верт. стены
    assert all(cage[gx, y0] and cage[gx, y1] for gx in xs)  # обе гор. стены
    return cage

def run(cage, anim=False):
    Ezx = np.zeros((N,N)); Ezy = np.zeros((N,N))
    Hx = np.zeros((N,N-1)); Hy = np.zeros((N-1,N))
    en = 0.0; pk_in = 0.0; pk_out = 0.0
    frames = []
    norm = SymLogNorm(linthresh=0.05, linscale=1.0, vmin=-1.0, vmax=1.0, base=10)
    for t in range(n_steps):
        Ez = Ezx + Ezy
        Hx = Dy_h*Hx - Cy_h*((Ez[:,1:]-Ez[:,:-1])/dx)/mu0
        Hy = Dx_h*Hy + Cx_h*((Ez[1:,:]-Ez[:-1,:])/dx)/mu0
        Ezx[1:N-1,:] = Dx_n[1:N-1,:]*Ezx[1:N-1,:] + Cx_n[1:N-1,:]*((Hy[1:]-Hy[:-1])/dx)/eps0
        Ezy[:,1:N-1] = Dy_n[:,1:N-1]*Ezy[:,1:N-1] - Cy_n[:,1:N-1]*((Hx[:,1:]-Hx[:,:-1])/dx)/eps0
        Ezx[0,:] *= Dx_n[0,0]; Ezx[-1,:] *= Dx_n[-1,0]
        Ezy[:,0] *= Dy_n[0,0]; Ezy[:,-1] *= Dy_n[0,0]
        if cage is not None:
            Ezx[cage] = 0.0; Ezy[cage] = 0.0
        pulse = np.exp(-((t*dt-t0)/tau)**2)
        Ezx[src_x, PML:N-PML] += 0.5*pulse
        Ezy[src_x, PML:N-PML] += 0.5*pulse
        Ez = Ezx + Ezy
        en += (Ez**2)[inner].sum()
        pk_in = max(pk_in, abs(Ez[probe_in]))
        pk_out = max(pk_out, abs(Ez[probe_out]))
        if anim and t % 10 == 0:
            fig = plt.figure(figsize=(4.6,4.2), dpi=140)
            plt.imshow(Ez.T, cmap='RdBu_r', norm=norm, origin='lower')
            plt.colorbar(label='Ez, V/m (log)', fraction=0.046)
            plt.title('step %d' % t, fontsize=11)
            plt.xticks([]); plt.yticks([])
            fig.tight_layout(); fig.canvas.draw()
            rgba = np.asarray(fig.canvas.renderer.buffer_rgba())
            img = Image.frombytes('RGBA', fig.canvas.get_width_height(), rgba.tobytes()).convert('RGB')
            frames.append(img.quantize(colors=256, dither=Image.Dither.NONE))
            plt.close(fig)
    return en, pk_in, pk_out, frames

en_free, pkf_in, pkf_out, _ = run(None)
print('free: E_in=%.1f  peak_in=%.5f' % (en_free, pkf_in))

# контрольный прогон + GIF исправленной клетки
c12 = make_cage(12)
en12, pki12, pko12, frames = run(c12, anim=True)
print('cage12: E_in=%.1f  peak_in=%.5f  peak_out=%.5f' % (en12, pki12, pko12))
print('cage12 shielding: energy %.1f dB, in %.1f dB, behind %.1f dB' % (
    10*np.log10(en_free/en12), 20*np.log10(pkf_in/pki12), 20*np.log10(pkf_out/pko12)))
frames[0].save('fdtd_cage.gif', save_all=True, append_images=frames[1:],
               duration=80, loop=0, optimize=False)
print('saved fdtd_cage.gif')

# свип по периоду
per = []
for step_c in (6, 10, 14, 20, 28, 40):
    cage = make_cage(step_c)
    en, _, _, _ = run(cage)
    db = 10*np.log10(en_free/en)
    per.append(db)
    print('step_c=%2d period=%.2f mm -> %.1f dB' % (step_c, step_c*dx*1e3, db))
np.save('sweep_per.npy', np.array(per))
