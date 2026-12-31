import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

N, dx = 300, 0.05e-3
c0, mu0, eps0 = 299_792_458.0, 4*np.pi*1e-7, 8.8541878128e-12
Z0 = np.sqrt(mu0/eps0)
dt = 0.7*dx/c0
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

x0, x1, y0, y1 = 140, 220, 90, 210
r_w = 2
def wall_points(a, b, step_c):
    n = max(int(round((b-a)/step_c)), 1)
    return np.linspace(a, b, n+1).astype(int)
cage = np.zeros((N,N), bool)
xs = wall_points(x0, x1, 12); ys = wall_points(y0, y1, 12)
for gx in xs:
    for gy in ys:
        if gx in (x0,x1) or gy in (y0,y1):
            cage[gx-r_w:gx+r_w+1, gy-r_w:gy+r_w+1] = True

src_x, tau, t0 = 40, 60*dt, 180*dt
probe_in, probe_out = (190,150), (270,150)
n_steps = 3000   # длина записи: разрешение ~3 ГГц

def run(cage_on):
    Ezx = np.zeros((N,N)); Ezy = np.zeros((N,N))
    Hx = np.zeros((N,N-1)); Hy = np.zeros((N-1,N))
    rec = np.zeros((n_steps, 2))
    for t in range(n_steps):
        Ez = Ezx + Ezy
        Hx = Dy_h*Hx - Cy_h*((Ez[:,1:]-Ez[:,:-1])/dx)/mu0
        Hy = Dx_h*Hy + Cx_h*((Ez[1:,:]-Ez[:-1,:])/dx)/mu0
        Ezx[1:N-1,:] = Dx_n[1:N-1,:]*Ezx[1:N-1,:] + Cx_n[1:N-1,:]*((Hy[1:]-Hy[:-1])/dx)/eps0
        Ezy[:,1:N-1] = Dy_n[:,1:N-1]*Ezy[:,1:N-1] - Cy_n[:,1:N-1]*((Hx[:,1:]-Hx[:,:-1])/dx)/eps0
        Ezx[0,:] *= Dx_n[0,0]; Ezx[-1,:] *= Dx_n[-1,0]
        Ezy[:,0] *= Dy_n[0,0]; Ezy[:,-1] *= Dy_n[0,0]
        if cage_on:
            Ezx[cage] = 0.0; Ezy[cage] = 0.0
        pulse = np.exp(-((t*dt-t0)/tau)**2)
        Ezx[src_x, PML:N-PML] += 0.5*pulse
        Ezy[src_x, PML:N-PML] += 0.5*pulse
        Ez = Ezx + Ezy
        rec[t,0] = Ez[probe_in]; rec[t,1] = Ez[probe_out]
    return rec

print('free run...'); rec_f = run(False)
print('cage run...'); rec_c = run(True)

w = np.hanning(n_steps)[:,None]
F_f = np.abs(np.fft.rfft(rec_f*w, axis=0))
F_c = np.abs(np.fft.rfft(rec_c*w, axis=0))
freqs = np.fft.rfftfreq(n_steps, d=dt)/1e9

with np.errstate(divide='ignore'):
    IL_in  = 20*np.log10(F_f[:,0]/np.maximum(F_c[:,0], 1e-30))
    IL_out = 20*np.log10(F_f[:,1]/np.maximum(F_c[:,1], 1e-30))
IL_in  = np.nan_to_num(IL_in,  neginf=-160)
IL_out = np.nan_to_num(IL_out, neginf=-160)

def smooth(x, k=5):
    y = np.convolve(x, np.ones(k)/k, mode='same')
    y[:2] = y[2]; y[-2:] = y[-3]
    return y
IL_in_s, IL_out_s = smooth(IL_in), smooth(IL_out)

print('  f_GHz   IL_in_dB  IL_out_dB')
for g in range(30, 301, 10):
    i = np.argmin(np.abs(freqs-g))
    print('%7d   %8.1f  %9.1f' % (g, IL_in_s[i], IL_out_s[i]))

fc = c0/(2*12*dx)/1e9   # критическая частота зазора: c/(2p)
fig, ax = plt.subplots(figsize=(7,4.4), dpi=130)
ax.plot(freqs, IL_in_s, label='внутри клетки')
ax.plot(freqs, IL_out_s, label='за клеткой')
ax.axvline(fc, color='gray', ls='--', lw=1,
           label='cutoff зазора: %.0f ГГц' % fc)
ax.set_xlabel('f, ГГц'); ax.set_ylabel('экранирование, дБ')
ax.set_ylim(-20, 80); ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig('freq_shield.png')
print('saved freq_shield.png')
