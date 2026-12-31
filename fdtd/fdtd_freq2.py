import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

N, dx = 300, 0.05e-3
c0, mu0, eps0 = 299_792_458.0, 4*np.pi*1e-7, 8.8541878128e-12
Z0 = np.sqrt(mu0/eps0); dt = 0.7*dx/c0
PML, m_ord, R0 = 12, 4, 1e-6
sigma_max = -(m_ord+1)*np.log(R0)/(2*Z0*PML*dx)
idx = np.arange(N, dtype=float)
def prof(pos):
    return sigma_max*np.maximum(np.maximum(PML-pos, pos-(N-1-PML))/PML, 0.0)**m_ord
kx_n2 = np.tile(prof(idx)[:,None],(1,N)); ky_n2 = np.tile(prof(idx)[None,:],(N,1))
kx_h2 = np.tile(prof(idx+0.5)[:,None],(1,N))[:N-1,:]
ky_h2 = np.tile(prof(idx+0.5)[None,:],(N,1))[:,:N-1]
def dc(k2):
    D = np.exp(-k2*dt); C = np.zeros_like(k2); nz = k2 > 1e-300
    C[nz] = (1-D[nz])/k2[nz]; C[~nz] = dt
    return D, C
Dx_n,Cx_n = dc(kx_n2); Dy_n,Cy_n = dc(ky_n2)
Dx_h,Cx_h = dc(kx_h2); Dy_h,Cy_h = dc(ky_h2)

x0, x1, y0, y1 = 140, 220, 90, 210; r_w = 2
def wall_points(a, b, step_c):
    n = max(int(round((b-a)/step_c)), 1)
    return np.linspace(a, b, n+1).astype(int)
cage = np.zeros((N,N), bool)
xs = wall_points(x0, x1, 12); ys = wall_points(y0, y1, 12)
for gx in xs:
    for gy in ys:
        if gx in (x0,x1) or gy in (y0,y1):
            cage[gx-r_w:gx+r_w+1, gy-r_w:gy+r_w+1] = True

src_x, t0 = 40, 180*dt
inner = np.zeros((N,N), bool); inner[x0+3:x1-2, y0+3:y1-2] = True
n_steps = 3000

def run(cage_on, f0=0.0, tau_s=None):
    Ezx = np.zeros((N,N)); Ezy = np.zeros((N,N))
    Hx = np.zeros((N,N-1)); Hy = np.zeros((N-1,N))
    pk_in = 0.0; rec = np.zeros(n_steps)
    ts = tau_s if tau_s else 60*dt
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
        pulse = np.exp(-((t*dt-t0)/ts)**2)
        if f0: pulse = pulse*np.sin(2*np.pi*f0*t*dt)
        Ezx[src_x, PML:N-PML] += 0.5*pulse
        Ezy[src_x, PML:N-PML] += 0.5*pulse
        Ez = Ezx + Ezy
        pk_in = max(pk_in, np.abs(Ez[inner]).max())
        rec[t] = Ez[190,150]
    return pk_in, rec

# 1) широкополосный прогон: кривая только там, где есть энергия
print('free broadband...'); pkf_bb, rec_f = run(False)
print('cage broadband...'); pkc_bb, rec_c = run(True)
print('broadband peak-in: free %.5f cage %.5f -> %.1f dB' % (pkf_bb, pkc_bb, 20*np.log10(pkf_bb/pkc_bb)))
w = np.hanning(n_steps)
F_f = np.abs(np.fft.rfft(rec_f*w)); F_c = np.abs(np.fft.rfft(rec_c*w))
freqs = np.fft.rfftfreq(n_steps, d=dt)/1e9
IL = 20*np.log10(np.maximum(F_f,1e-30)/np.maximum(F_c,1e-30))
valid = F_f > 1e-3*F_f.max()

# 2) несущие: по 2 прогона на точку
carriers = [10, 20, 40, 70, 100]
pts = []
for f0 in carriers:
    print('carrier %d GHz...' % f0)
    pkf, _ = run(False, f0*1e9, 120*dt)
    pkc, _ = run(True,  f0*1e9, 120*dt)
    pts.append((f0, 20*np.log10(pkf/pkc)))
    print('  -> %.1f dB' % pts[-1][1])

fig, ax = plt.subplots(figsize=(7.6,4.6), dpi=130)
ax.plot(freqs[valid], IL[valid], lw=1.2, label='broadband (валидная зона)')
ax.axvspan(100, 4283, color='0.9', zorder=0)
ax.text(1400, 55, 'шумовой пол\n(не физика)', fontsize=9, color='0.35')
ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o', color='tab:red', ms=7,
        label='несущие')
a, b = 80*0.05e-3, 120*0.05e-3
for (m,n) in [(0,1),(1,1),(2,0),(2,2),(3,0)]:
    fmn = c0/2*np.sqrt((m/a)**2+(n/b)**2)/1e9
    ax.axvline(fmn, color='gray', ls=':', lw=0.8)
    ax.text(fmn+2, 46, '(%d,%d)' % (m,n), fontsize=7, color='gray')
ax.set_xlabel('f, ГГц'); ax.set_ylabel('экранирование внутри, дБ')
ax.set_xlim(0, 160); ax.set_ylim(-30, 75); ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig('freq_fixed.png')
print('saved freq_fixed.png')
