import numpy as np, json, sys

def spec(C):
    w = np.linalg.eigvalsh(C)
    w = np.clip(w, 1e-15, None); w = w / w.sum()
    return float(-(w * np.log(w)).sum()), float(-np.log((w**2).sum()))

path = sys.argv[1]
d = np.load(path); print('ключи:', d.files)
R = np.asarray(d['R1'] if 'R1' in d.files else d[d.files[0]])
print('форма:', R.shape)
if R.ndim == 3:                    # (кубы, читатели, время)
    R = R.mean(axis=1)             # усредняем читателей -> траектория куба
R = np.atleast_2d(R)
NG, T = R.shape                    # строки — кубы, столбцы — время
X = R - R.mean(axis=1, keepdims=True)
X = X / (X.std(axis=1, keepdims=True) + 1e-12)
C = (X @ X.T) / T
np.fill_diagonal(C, 1.0)

S1, S2 = spec(C)
print(f'полная энтропия: S1={S1:.3f} S2={S2:.3f}')

ls, Ss = [], []
for l in range(2, NG + 1, 4):
    ls.append(l); Ss.append(spec(C[:l, :l])[0])
ls = np.array(ls, float); Ss = np.array(Ss)
m = ls > 20
a, b = np.polyfit(np.log(ls[m]), Ss[m], 1)
print(f'фит S(l): a={a:.4f} -> c_eff=3a={3 * a:.3f}')

S_tot, _ = spec(C)
Icube = np.array([S_tot - spec(C[np.ix_(np.delete(np.arange(NG), i),
                                        np.delete(np.arange(NG), i))])[0]
                  for i in range(NG)])
top = np.argsort(Icube)[:10]
print('10 наименее связанных кубов (кандидаты на сон):')
print([(int(i), round(float(Icube[i]), 3)) for i in top])
json.dump({'S1': S1, 'S2': S2, 'c_eff': 3 * a,
           'рейтинг': [int(i) for i in top]},
          open(path + '.ent.json', 'w'))
