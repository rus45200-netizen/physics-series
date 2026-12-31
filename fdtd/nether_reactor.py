# nether_reactor.py — реактор незера на волнах: ядро пульсирует,
# кольцо резонирует, потом выгорает (FDTD 2D, TEz)
import numpy as np

N, c, f = 121, 0.5, 0.12     # сетка, скорость, частота пульса ядра
T_pulse = 120                # тактов "зажигания", потом камень выгорает
core = N // 2

Y, X = np.mgrid[0:N, 0:N]
R = np.sqrt((X - core)**2 + (Y - core)**2)
block = np.abs(R - 18.0) < 1.5          # кольцо кобальтового камня
eps = np.ones((N, N)); eps[block] = 4.0 # в камне волна медленнее -> отражается
burnt = np.zeros((N, N), bool)

Ez = np.zeros((N, N)); Hx = np.zeros((N, N)); Hy = np.zeros((N, N))
damp = np.ones((N, N)); k = 14          # мягкая рамка, чтобы волны не звенели
ramp = np.linspace(1.0, 0.05, k)
damp[:k, :] *= ramp[:, None]; damp[-k:, :] *= ramp[::-1][:, None]
damp[:, :k] *= ramp[None, :]; damp[:, -k:] *= ramp[::-1][None, :]

def ascii_snapshot(E, step=3):
    chars, neg = " .oO@", "-oO@"
    S = E[::step, ::step]
    mx = np.abs(S).max() + 1e-12
    q = (np.abs(S) / mx * (len(chars) - 1)).astype(int)
    return "\n".join("".join(
        (chars[v] if s >= 0 else (neg[v] if v > 0 else " "))
        for v, s in zip(row, srow))
        for row, srow in zip(q, S))

snaps, e_hist = {}, []
for t in range(300):
    A = 2.0 if t < T_pulse else 0.0
    Ez[core-1:core+2, core-1:core+2] += A * np.sin(2*np.pi*f*t)
    Ez[1:-1,1:-1] += c*((Hy[1:-1,1:-1] - Hy[1:-1,:-2])
                        - (Hx[1:-1,1:-1] - Hx[:-2,1:-1])) / eps[1:-1,1:-1]
    Ez *= damp
    Ez[burnt] *= 0.90
    Hx[1:-1,1:-1] -= c*(Ez[2:,1:-1] - Ez[1:-1,1:-1])   # dEz/dy
    Hy[1:-1,1:-1] += c*(Ez[1:-1,2:] - Ez[1:-1,1:-1])   # dEz/dx
    if t == T_pulse:
        burnt |= block   # реактор выгорел: камень стал поглощать
    if t in (60, 119, 200):
        snaps[t] = Ez.copy()
    e_hist.append(float(np.sqrt((Ez**2).mean())))

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for ax, (t, E) in zip(axes, snaps.items()):
        ax.imshow(E, cmap='RdBu_r', vmin=-1.5, vmax=1.5, origin='lower')
        ax.set_title(f"t={t}: {'работа' if t < T_pulse else 'выгорание'}")
        ax.set_xticks([]); ax.set_yticks([])
        th = np.linspace(0, 2*np.pi, 200)
        ax.plot(core + 18*np.cos(th), core + 18*np.sin(th), 'k--', lw=0.5, alpha=0.6)
    fig.savefig('reactor_phases.png', dpi=110)
    print("снимки сохранены: reactor_phases.png")
except ImportError:
    for t, E in snaps.items():
        print(f"\n=== t={t}: {'работа' if t < T_pulse else 'выгорание'} ===")
        print(ascii_snapshot(E))

peak = max(e_hist[:T_pulse])
after = np.array(e_hist[T_pulse:T_pulse+150])
nz = np.where(after > 1e-6)[0]
tau = -1.0 / np.polyfit(np.arange(len(nz)), np.log(after[nz]), 1)[0] if len(nz) > 10 else float('nan')
print(f"\nреактор: пик поля {peak:.3f}, выгорание ~{tau:.0f} тактов")
print(f"длина волны {c/f:.1f} ячеек, по кольцу укладывается {2*np.pi*18/(c/f):.0f} волн")
