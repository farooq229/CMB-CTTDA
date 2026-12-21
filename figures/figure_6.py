"""Figure 6 - active condition labelling and mean shift compensation (standalone).

1 the unlabelled windows of a new condition are clustered into 2C clusters
2 the expert labels the most typical window of each cluster; the whole cluster takes that label
3 labelled classes take the centroid of their windows as the new mean; a class without a label
  is moved from the reference module by the pool mean shift (classes 1, 2 labelled, class 3 not)
New condition in purple, reference module in blue, as in Figures 1-6.

Run:  python figure_6.py
Out:  ../rendered/figure_6.pdf
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Ellipse, Rectangle, Wedge

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, '..', 'rendered')

# ---------------------------------------------------------------- font
_FONT_DIRS = [
    os.path.expandvars(r'%LOCALAPPDATA%\Programs\MiKTeX\fonts\opentype\public\tex-gyre'),
    r'C:\ProgramData\MiKTeX\fonts\opentype\public\tex-gyre',
    '/usr/share/texmf/fonts/opentype/public/tex-gyre',
    '/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre',
]
FAMILY = 'DejaVu Sans'
for d in _FONT_DIRS:
    files = glob.glob(os.path.join(d, 'texgyreheros-*.otf'))
    if files:
        for f in files:
            fm.fontManager.addfont(f)
        FAMILY = 'TeX Gyre Heros'
        break

# ---------------------------------------------------------------- style
S, M, L = 7.0, 8.0, 8.6
plt.rcParams.update({'font.family': FAMILY, 'mathtext.fontset': 'stixsans', 'font.size': M,
                     'axes.linewidth': 0.6, 'pdf.fonttype': 42})
DPI = 600
WIN = 7.16                           # figure width in inches (double column)
U = 0.04                             # inches per canvas unit -> canvas is 179 units wide
INK, INK2, GRAY, LG = '#1b1b1a', '#4d4c49', '#a5a49e', '#e4e3de'
COND = ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6']      # conditions / modules (Figure 1)
ZC = '#334155'
PANEL = '#fbfbfa'
REF, NEW = COND[0], COND[3]                              # reference module, new condition
MK = ['o', 's', '^']                                     # class 1, 2, 3

# the pool: 2C = 6 clusters; the new condition shows classes 1 and 2 only
CENT = [(12.0, 41.0), (26.0, 44.0), (40.0, 40.0), (12.0, 22.0), (27.0, 19.0), (41.0, 23.0)]
CLS = [0, 1, 0, 1, 0, 1]
_rng = np.random.default_rng(11)
PTS = [np.array(c) + _rng.normal(size=(10, 2)) * [2.1, 1.7] for c in CENT]


# ---------------------------------------------------------------- drawing helpers
def canvas(Y):
    X = WIN / U
    fig = plt.figure(figsize=(WIN, Y * U), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.axis('off')
    return fig, ax


def T(ax, x, y, s, size=S, c=INK, ha='center', va='center', w='normal', z=8):
    ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, fontweight=w, linespacing=1.1, zorder=z)


def box(ax, x, y, w, h, fc='white', ec=INK2, lw=0.7, z=2, ls='-'):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(ax, x1, y1, x2, y2, c=INK2, lw=0.8, z=6, ms=6, ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), zorder=z,
                arrowprops=dict(arrowstyle='-|>', color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=ms))


def tint(c, a):
    r = np.array(to_rgb(c))
    return tuple(1 - a * (1 - r))


def panel(ax, x, y, w, h, num, title, sub):
    box(ax, x, y, w, h, fc=PANEL, ec=GRAY, lw=0.8, z=0.5, ls=(0, (3.0, 2.0)))
    bx, by = x + 3.4, y + h - 3.7
    ax.add_patch(Circle((bx, by), 2.0, fc=ZC, ec='none', zorder=6))
    T(ax, bx, by - 0.05, str(num), c='white', w='normal')
    T(ax, bx + 3.2, by, title, size=L, w='normal', ha='left')
    T(ax, bx + 3.2, by - 4.0, sub, c=INK, ha='left')


def person(ax, x, y, c=ZC):
    ax.add_patch(Circle((x, y + 2.6), 1.6, fc=c, ec='none', zorder=5))
    ax.add_patch(Wedge((x, y - 1.2), 2.9, 0, 180, fc=c, ec='none', zorder=5))


def cluster_ring(ax, c):
    ax.add_patch(Ellipse(c, 12.0, 10.0, fc=tint(NEW, 0.07), ec=NEW, lw=0.6, ls=(0, (2.0, 1.4)), zorder=2))


def typicality(p, K=4):
    d = np.linalg.norm(p[:, None] - p[None], axis=2)
    d.sort(1)
    return 1.0 / d[:, 1:K + 1].mean(1)


# ---------------------------------------------------------------- panels
def pool(ax, ox):
    panel(ax, ox, 2, 54, 66, 1, 'Pool and cluster', 'new-condition windows, no labels yet')
    for c, p in zip(CENT, PTS):
        cluster_ring(ax, (ox + c[0], c[1]))
        ax.scatter(ox + p[:, 0], p[:, 1], s=5.0, c=NEW, lw=0, zorder=4)
    T(ax, ox + 27.0, 10.0, 'dashed: k-means clusters', c=NEW)
    T(ax, ox + 27.0, 6.4, 'Up to $2C$ clusters in total', c=INK)


def query(ax, ox):
    panel(ax, ox, 2, 56, 66, 2, 'One label per cluster', 'darker = more typical (dense neighbours)')
    for c, p, k in zip(CENT, PTS, CLS):
        cx, cy = ox + c[0], c[1]
        cluster_ring(ax, (cx, cy))
        ty = typicality(p)
        a = 0.25 + 0.75 * (ty - ty.min()) / (np.ptp(ty) + 1e-9)
        best = int(np.argmax(ty))
        for j, (q, aj) in enumerate(zip(p, a)):
            if j != best:
                ax.plot(ox + q[0], q[1], marker=MK[k], ms=2.6, mfc=tint(NEW, aj), mec='none', zorder=4)
        q = p[best]
        ax.plot(ox + q[0], q[1], marker='*', ms=7.0, mfc=ZC, mec='white', mew=0.4, zorder=6)
        # the expert's answer, given to the whole cluster
        box(ax, cx + 3.6, cy + 3.2, 2.8, 2.8, fc='white', ec=ZC, lw=0.5, z=7)
        ax.plot(cx + 5.0, cy + 4.6, marker=MK[k], ms=2.8, mfc=ZC, mec='none', zorder=8)
    person(ax, ox + 6.4, 7.0)
    ax.plot(ox + 12.0, 11.4, marker='*', ms=6.5, mfc=ZC, mec='white', mew=0.4, zorder=6)
    T(ax, ox + 13.6, 11.4, '= most typical window', c=INK, ha='left')
    T(ax, ox + 11.0, 8.0, 'the expert labels only this one;', c=INK, ha='left')
    T(ax, ox + 11.0, 4.7, 'its cluster takes the label', c=INK, ha='left')


def build(ax, ox):
    panel(ax, ox, 2, 55, 66, 3, 'New module', 'labelled means + one shift for the rest')
    ref = [np.array([ox + 8.0, 31.0]), np.array([ox + 20.0, 27.0]), np.array([ox + 12.0, 42.0])]
    rc = np.mean(ref, axis=0)                             # centre of the reference means
    new = [np.array([ox + 32.0, 39.0]), np.array([ox + 44.0, 33.0])]
    pc = np.mean(new, axis=0)                             # pool centre (classes 1, 2 only)
    D = pc - rc                                           # pool mean shift
    new.append(ref[2] + D)
    # reference module (blue, hollow)
    for k in range(3):
        ax.plot(*ref[k], marker=MK[k], ms=6.0, mfc='white', mec=REF, mew=1.2, zorder=6)
    ax.plot(*rc, marker='+', ms=7.0, mew=1.3, color=REF, zorder=6)
    T(ax, ox + 14.0, 20.4, 'reference\nmodule', c=REF)
    # new module (purple)
    for k in range(2):
        ax.plot(*new[k], marker=MK[k], ms=6.0, mfc=NEW, mec='white', mew=0.5, zorder=7)
    ax.plot(*new[2], marker=MK[2], ms=6.2, mfc='white', mec=NEW, mew=1.2, zorder=7)
    ax.plot(*pc, marker='+', ms=7.0, mew=1.3, color=NEW, zorder=6)
    T(ax, ox + 44.0, 26.4, 'new\nmodule', c=NEW)
    # the pool mean shift, applied to the class without a label
    u = D / np.linalg.norm(D)
    arrow(ax, *(rc + 1.4 * u), *(pc - 1.6 * u), c=ZC, lw=1.0, ms=7)
    arrow(ax, *(ref[2] + 1.6 * u), *(new[2] - 1.8 * u), c=ZC, lw=1.0, ms=7, ls=(0, (3.0, 1.8)))
    mid = rc + 0.5 * D
    T(ax, mid[0] + 4.0, mid[1] - 3.4, r'$\bar{\Delta}$ (pool centre shift)', c=ZC)
    mid2 = ref[2] + 0.5 * D
    T(ax, mid2[0], mid2[1] - 2.4, r'same $\bar{\Delta}$', c=ZC)
    T(ax, new[2][0], new[2][1] + 3.8, 'class 3: no label', c=NEW)
    # key
    ax.plot(ox + 5.0, 11.4, marker='+', ms=5.5, mew=1.1, color=INK2, zorder=6)
    T(ax, ox + 7.0, 11.4, 'centre of the class means', c=INK, ha='left')
    ax.plot(ox + 5.0, 8.0, marker='o', ms=4.6, mfc=NEW, mec='white', mew=0.4, zorder=6)
    T(ax, ox + 7.0, 8.0, 'mean of the labelled windows', c=INK, ha='left')
    ax.plot(ox + 5.0, 4.6, marker='^', ms=4.6, mfc='white', mec=NEW, mew=1.0, zorder=6)
    T(ax, ox + 7.0, 4.6, r'reference mean moved by $\bar{\Delta}$', c=INK, ha='left')

def main():
    fig, ax = canvas(70)
    pool(ax, 2.0)
    query(ax, 61.0)
    build(ax, 122.0)
    for xa in (56.4, 117.4):
        arrow(ax, xa, 35.0, xa + 4.2, 35.0, c=ZC, lw=1.4, ms=8)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'figure_6.pdf')
    fig.savefig(out, dpi=DPI, facecolor='white')
    print('saved', os.path.abspath(out))


if __name__ == '__main__':
    main()
