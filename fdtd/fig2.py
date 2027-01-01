#!/usr/bin/env python3
# fig2.py — рисунок 2 статьи: схема установки (пропорции примерные,
# TODO: подставить фактические координаты из make_eps)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
import numpy as np

fig, ax = plt.subplots(figsize=(10, 5.5))

# коробка
ax.add_patch(Rectangle((0, 0), 10, 4, fill=False, lw=2))

# двойная верхняя стенка со щелями: две линии, в щелях разрыв
slits, w = [2.5, 5.0, 7.5], 0.4
y1, y2 = 3.85, 4.15
for y in (y1, y2):
    x = 0.0
    for xs in slits:
        ax.plot([x, xs - w / 2], [y, y], "k", lw=3)
        x = xs + w / 2
    ax.plot([x, 10], [y, y], "k", lw=3)
for xs in (0.0, 10.0):
    ax.plot([xs, xs], [y1, y2], "k", lw=3)
ax.text(5, 4.32, "щели ×3 (w)", ha="center", fontsize=9)

# источник и слушатели
ax.plot(5, 0.7, "*", ms=15, color="crimson")
ax.annotate("источник\n(строка 10)", (5, 0.7), (5.2, 1.05), fontsize=9)
ls = np.linspace(0.3, 9.7, 48)
ax.plot(ls, np.full(48, 0.15), "o", ms=3, color="navy")
for i in (0, 47):
    ax.plot(ls[i], 0.15, "o", ms=7, color="deepskyblue", mec="k")
ax.text(0.3, -0.22, "слушатели ×48; рабочая точка: №0 и №47", fontsize=9, color="navy")

# прямой луч (красный) и затухающие моды (зелёные)
ax.add_patch(FancyArrowPatch((5.0, 3.7), (5.0, 0.35),
             arrowstyle="->", color="crimson", ls="--", lw=1.5))
ax.annotate("прямой луч:\nокно [0,60), k=2", (5.0, 2.0), (5.5, 2.15),
            color="crimson", fontsize=9)
t = np.linspace(0, 1, 400)
for x0 in (0.6, 9.4):
    yy = 0.5 + 2.8 * t
    xx = x0 + 0.35 * np.exp(-2.2 * t) * np.sin(12 * t)
    ax.plot(xx, yy, color="green", lw=1)
ax.annotate("затухающие моды:\nхвост [180,240), k=24", (0.75, 2.6), (1.3, 2.9),
            color="green", fontsize=9)

# врезка: устройство двойной стенки
axi = ax.inset_axes([0.64, 0.5, 0.33, 0.42])
axi.set_xlim(0, 1); axi.set_ylim(0, 1); axi.axis("off")
axi.plot([0, 0.35], [0.7, 0.7], "k", lw=3)
axi.plot([0.65, 1], [0.7, 0.7], "k", lw=3)
axi.plot([0, 0.35], [0.3, 0.3], "k", lw=3)
axi.plot([0.65, 1], [0.3, 0.3], "k", lw=3)
axi.plot([0.35, 0.35], [0.3, 0.7], "k:", lw=1)
axi.plot([0.65, 0.65], [0.3, 0.7], "k:", lw=1)
axi.annotate("", (0.5, 0.7), (0.5, 0.3), arrowprops=dict(arrowstyle="<->"))
axi.text(0.52, 0.45, "d", fontsize=10)
axi.annotate("", (0.35, 0.85), (0.65, 0.85), arrowprops=dict(arrowstyle="<->"))
axi.text(0.47, 0.88, "w", fontsize=10)
axi.set_title("врезка: двойная стенка", fontsize=8)

ax.set_xlim(-0.3, 10.3); ax.set_ylim(-0.45, 4.6)
ax.set_aspect("equal"); ax.axis("off")
fig.savefig("figs/fig_setup.png", dpi=150, bbox_inches="tight")
print("сохранено: figs/fig_setup.png")
