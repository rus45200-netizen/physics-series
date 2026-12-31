import numpy as np
N, dx = 512, 0.4
x = (np.arange(N)-N//2)*dx
X, Y = np.meshgrid(x, x, indexing='ij')
kx = 2*np.pi*np.fft.fftfreq(N, d=dx)
KX, KY = np.meshgrid(kx, kx, indexing='ij')
dt, V0 = 0.02, 16.0
hK = np.exp(-0.5j*(KX**2+KY**2)*dt)
jy = np.arange(N)-N//2
slit_y = (np.abs(jy*dx) >= 2.4) & (np.abs(jy*dx) <= 3.6)
slit2d = np.zeros((N, N), bool); slit2d[:, slit_y] = True
wall1d = np.abs(X) <= 3.2
V = np.where(wall1d & ~slit2d, V0, 0.0)
hV = np.exp(-0.5j*V*dt)
g = (np.maximum(0, np.abs(X)-90)/8)**2
g = np.maximum(g, 4*(np.maximum(0, np.abs(Y)-90)/8)**2)
Dg = np.exp(-g*dt)
psi = np.exp(-(X+60.0)**2/144.0 - Y**2/144.0 + 1j*4.0*X)
psi /= np.sqrt((np.abs(psi)**2).sum()*dx*dx)
c0 = N//2
for t in range(1501):
    psi = hV*psi
    psi = np.fft.ifft2(hK*np.fft.fft2(psi))
    psi = hV*psi
    psi *= Dg
    tt = round(t*dt, 6)
    if tt in (24.0, 28.0, 32.0):
        for name, plane in (('za stenkoy x=10', 25), ('ekran x=70', 175)):
            s = np.abs(psi[plane]).copy()
            sym = np.abs(s[c0+1:] - s[c0-1:0:-1]).max()/s.max()
            env = np.convolve(s, np.ones(21)/21, mode='same')
            res = s - env
            F = np.abs(np.fft.fft(res)); kk = 2*np.pi*np.fft.fftfreq(N, d=dx)
            i = np.argmax(F[5:60]) + 5
            print('%s t=%.0f: sym=%.4f  ryab: k=%.2f period=%.2f (%.0f yach)' %
                  (name, tt, sym, kk[i], 2*np.pi/kk[i], 2*np.pi/kk[i]/dx))
