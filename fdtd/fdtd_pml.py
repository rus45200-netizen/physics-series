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
PML, m_ord, R0 = 12, 4, 1e-6          # R0=1e-8 нестабилен при CFL 0.7!
sigma_max = -(m_ord+1)*np.log(R0)/(2*Z0*PML*dx)

# профили сигм: узлы и полуузлы (степень m=4)
idx = np.arange(N, dtype=float)
def prof(pos):
    return sigma_max*np.maximum(np.maximum(PML-pos, pos-(N-1-PML))/PML, 0.0)**m_ord
kx_n2 = np.tile(prof(idx)[:,None], (1,N))
ky_n2 = np.tile(prof(idx)[None,:], (N,1))
kx_h2 = np.tile(prof(idx+0.5)[:,None], (1,N))[:N-1,:]
ky_h2 = np.tile(prof(idx+0.5)[None,:], (N,1))[:,:N-1]

# экспоненциальный интегратор: d = exp(-k*dt), c = (1-d)/k
def dc(k2):
    D = np.exp(-k2*dt); C = np.zeros_like(k2)
    nz = k2 > 1e-300
    C[nz] = (1-D[nz])/k2[nz]
    C[~nz] = dt
    return D, C
Dx_n,Cx_n = dc(kx_n2); Dy_n,Cy_n = dc(ky_n2)
Dx_h,Cx_h = dc(kx_h2); Dy_h,Cy_h = dc(ky_h2)

X, Y = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
wire = np.hypot(X-N//2, Y-N//2)*dx <= 0.25e-3
# wire = np.zeros((N,N), bool)   # <- контроль без проволоки

# расщеплённое поле Берендера: Ez = Ezx + Ezy
Ezx = np.zeros((N,N)); Ezy = np.zeros((N,N))
Hx = np.zeros((N,N-1)); Hy = np.zeros((N-1,N))
src_x, src_half, tau, t0 = 60, 4, 60*dt, 180*dt

norm = SymLogNorm(linthresh=0.05, linscale=1.0, vmin=-1.0, vmax=1.0, base=10)
frames = []
for t in range(n_steps):
    Ez = Ezx + Ezy
    Hx = Dy_h*Hx - Cy_h*((Ez[:,1:]-Ez[:,:-1])/dx)/mu0
    Hy = Dx_h*Hy + Cx_h*((Ez[1:,:]-Ez[:-1,:])/dx)/mu0
    Ezx[1:N-1,:] = Dx_n[1:N-1,:]*Ezx[1:N-1,:] + Cx_n[1:N-1,:]*((Hy[1:]-Hy[:-1])/dx)/eps0
    Ezy[:,1:N-1] = Dy_n[:,1:N-1]*Ezy[:,1:N-1] - Cy_n[:,1:N-1]*((Hx[:,1:]-Hx[:,:-1])/dx)/eps0
    Ezx[0,:] *= Dx_n[0,0]; Ezx[-1,:] *= Dx_n[-1,0]
    Ezy[:,0] *= Dy_n[0,0]; Ezy[:,-1] *= Dy_n[0,0]
    Ezx[wire] = 0.0; Ezy[wire] = 0.0
    pulse = np.exp(-((t*dt-t0)/tau)**2)
    Ezx[src_x, N//2-src_half:N//2+src_half] += 0.5*pulse
    Ezy[src_x, N//2-src_half:N//2+src_half] += 0.5*pulse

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
    if t in (100, 360, 450, 600, 690):
        print('step %d: E^2 = %.4f' % (t, ((Ezx+Ezy)**2).sum()))

frames[0].save('fdtd_pml.gif', save_all=True, append_images=frames[1:],
               duration=80, loop=0, optimize=False)
print('saved fdtd_pml.gif')
