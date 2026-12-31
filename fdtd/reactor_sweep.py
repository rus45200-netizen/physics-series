# reactor_sweep.py — резонансный свип: на каких f кольцо поёт громче всех
import numpy as np

N, c = 121, 0.5
core = N // 2
Y, X = np.mgrid[0:N, 0:N]
R = np.sqrt((X - core)**2 + (Y - core)**2)
block = np.abs(R - 18.0) < 1.5
inside = R < 14.0                     # полость внутри кольца — тут меряем отклик
eps = np.ones((N, N)); eps[block] = 4.0

damp = np.ones((N, N)); k = 14
ramp = np.linspace(1.0, 0.05, k)
damp[:k, :] *= ramp[:, None]; damp[-k:, :] *= ramp[::-1][:, None]
damp[:, :k] *= ramp[None, :]; damp[:, -k:] *= ramp[::-1][None, :]

def run(f, T_pulse=120, T_total=200):
    Ez = np.zeros((N, N)); Hx = np.zeros((N, N)); Hy = np.zeros((N, N))
    peak_in = 0.0
    for t in range(T_total):
        if t < T_pulse:
            Ez[core-1:core+2, core-1:core+2] += 2.0 * np.sin(2*np.pi*f*t)
        Ez[1:-1,1:-1] += c*((Hy[1:-1,1:-1] - Hy[1:-1,:-2])
                            - (Hx[1:-1,1:-1] - Hx[:-2,1:-1])) / eps[1:-1,1:-1]
        Ez *= damp
        Hx[1:-1,1:-1] -= c*(Ez[2:,1:-1] - Ez[1:-1,1:-1])
        Hy[1:-1,1:-1] += c*(Ez[1:-1,2:] - Ez[1:-1,1:-1])
        peak_in = max(peak_in, float(np.sqrt((Ez[inside]**2).mean())))
    return peak_in

freqs = np.arange(0.05, 0.251, 0.01)
peaks = []
print(f"{'f':>5} | отклик в полости")
for f in freqs:
    p = run(f)
    peaks.append(p)
    bar = '#' * int(p / max(0.01, max(peaks)) * 30)
    print(f"{f:.2f} | {p:.3f} {bar}")
peaks = np.array(peaks)
best = freqs[peaks.argmax()]
print(f"\nгромче всех поёт f = {best:.2f} (длина волны {c/best:.1f} ячеек)")
print(f"по кольцу укладывается {2*np.pi*18/(c/best):.0f} волн")

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 4))
    plt.plot(freqs, peaks, 'o-', color='crimson')
    plt.axvline(best, ls='--', alpha=0.5)
    plt.xlabel('частота f'); plt.ylabel('пик RMS в полости')
    plt.title('резонансная характеристика кольца незеррака')
    plt.tight_layout(); plt.savefig('reactor_sweep.png', dpi=110)
    print("спектр сохранён: reactor_sweep.png")
except ImportError:
    pass
