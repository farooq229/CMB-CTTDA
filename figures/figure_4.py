"""Figure 4 - geometry of the bank in a two-dimensional feature space (standalone).

a  a module stores one mean per class and one shared covariance (same ellipse for every class)
b  a new condition moves all class means by about one shift delta; labelled classes take the
   mean of their windows, an unlabelled class is moved from the old module by the same shift
c  a window outside every novelty radius reveals an unseen fault
Colours as in Figures 1-4.

Run:  python figure_4.py
Out:  ../rendered/figure_4.pdf
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Ellipse, Rectangle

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
FAULT = '#b4177a'
ZC = '#334155'
PANEL = '#fbfbfa'
MK = ['o', 's', '^']                                     # healthy, inner race, outer race

EW, EH, EA = 13.0, 7.0, 30.0                             # shared covariance ellipse (w, h, angle)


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


def panel(ax, x, y, w, h, tag, title, sub):
    box(ax, x, y, w, h, fc=PANEL, ec=GRAY, lw=0.8, z=0.5, ls=(0, (3.0, 2.0)))
    bx, by = x + 3.4, y + h - 3.7
    ax.add_patch(Circle((bx, by), 2.0, fc=ZC, ec='none', zorder=6))
    T(ax, bx, by - 0.1, tag, c='white', w='normal')
    T(ax, bx + 3.2, by, title, size=L, w='normal', ha='left')
    T(ax, bx + 3.2, by - 4.0, sub, c=INK, ha='left')


def cloud(ax, rng, mean, c, m, n=14, s=5.0, alpha=1.0):
    """Windows of one class: spread along the shared covariance."""
    u = rng.normal(size=(n, 2)) * [EW / 4.4, EH / 4.4]
    a = np.deg2rad(EA)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p = u @ R.T + mean
    ax.scatter(p[:, 0], p[:, 1], s=s, c=[tint(c, alpha)], marker=m, lw=0, zorder=4)


def ell(ax, mean, c, k=1.0, ls='-', fill=0.16, lw=0.8, z=3):
    ax.add_patch(Ellipse(mean, EW * k, EH * k, angle=EA, fc=tint(c, fill) if fill else 'none', ec=c, lw=lw,
                         ls=ls, zorder=z))


def mean_mark(ax, p, z=7):
    ax.plot(*p, marker='+', ms=7.0, mew=1.3, color=ZC, zorder=z)


def axes2d(ax, ox, oy):
    arrow(ax, ox, oy, ox + 7.0, oy, c=GRAY, lw=0.6, ms=4.5)
    arrow(ax, ox, oy, ox, oy + 7.0, c=GRAY, lw=0.6, ms=4.5)
    T(ax, ox + 7.6, oy, '$z_1$', c=INK, ha='left')
    T(ax, ox, oy + 8.6, '$z_2$', c=INK)


# ---------------------------------------------------------------- panels
def module_panel(ax, ox):
    panel(ax, ox, 2, 56, 62, 'a', 'One condition module', 'class means + one shared covariance')
    axes2d(ax, ox + 3.5, 5.5)
    rng = np.random.default_rng(1)
    means = [np.array([ox + 17, 19.0]), np.array([ox + 35, 21.0]), np.array([ox + 25, 34.0])]
    for mu, m in zip(means, MK):
        ell(ax, mu, COND[0])
        cloud(ax, rng, mu, COND[0], m)
        mean_mark(ax, mu)
    # call-outs instead of a legend
    T(ax, ox + 53.0, 45.0, 'class mean $\\mu_{m,c}$', c=ZC, ha='right')
    ax.plot([ox + 36.5, ox + 26.2], [43.6, 35.4], color=ZC, lw=0.5, zorder=6)
    T(ax, ox + 53.0, 9.0, 'same ellipse for every\nclass: shared $\\Sigma$', c=COND[0], ha='right')
    ax.plot([ox + 40.0, ox + 39.4], [11.8, 17.6], color=COND[0], lw=0.5, zorder=6)


def shift_panel(ax, ox):
    panel(ax, ox, 2, 56, 62, 'b', 'New condition, new module', 'all class means move by one shift $\\delta$')
    axes2d(ax, ox + 3.5, 5.5)
    rng = np.random.default_rng(2)
    old = [np.array([ox + 11, 17.0]), np.array([ox + 25, 17.5]), np.array([ox + 17, 29.0])]
    d = np.array([22.0, 9.0])
    new = [mu + d for mu in old]
    # old module M1: faded
    for mu, m in zip(old, MK):
        ell(ax, mu, COND[0], fill=0.10, lw=0.6)
        ax.plot(*mu, marker=m, ms=4.4, mfc=COND[0], mec='white', mew=0.4, zorder=6)
    T(ax, ox + 18.0, 9.0, '$M_1$: old condition', c=COND[0])
    # new module M2
    for k, (mu, m) in enumerate(zip(new, MK)):
        labelled = k < 2
        if labelled:
            ell(ax, mu, COND[1], fill=0.16)
            cloud(ax, rng, mu, COND[1], m, n=12)
            ax.plot(*mu, marker=m, ms=4.8, mfc=COND[1], mec='white', mew=0.4, zorder=7)
        else:
            ell(ax, mu, COND[1], fill=0.0, ls=(0, (2.4, 1.6)))
            ax.plot(*mu, marker=m, ms=5.0, mfc='white', mec=COND[1], mew=1.0, zorder=7)
        arrow(ax, *(old[k] + 0.12 * d), *(mu - 0.12 * d), c=ZC, lw=0.8, ms=6, ls=(0, (3.0, 1.8)))
    mid = old[2] + 0.5 * d
    T(ax, mid[0] - 0.6, mid[1] + 2.8, '$\\delta$', size=M, c=ZC)
    T(ax, ox + 41.0, 9.0, '$M_2$: new condition', c=COND[1])
    # the unlabelled class is placed by the shift
    T(ax, ox + 53.0, 49.6, 'no label for this class:\nold mean moved by $\\delta$', c=COND[1], ha='right')
    ax.plot([new[2][0] + 1.0, new[2][0] + 2.6], [new[2][1] + 1.4, 46.6], color=COND[1], lw=0.5, zorder=6)


def radius_panel(ax, ox):
    panel(ax, ox, 2, 56, 62, 'c', 'Novelty radius', 'outside every radius = unseen fault')
    axes2d(ax, ox + 3.5, 5.5)
    rng = np.random.default_rng(3)
    means = [np.array([ox + 16, 18.0]), np.array([ox + 32, 20.0]), np.array([ox + 22, 32.0])]
    for mu, m in zip(means, MK):
        ell(ax, mu, COND[0])
        ell(ax, mu, COND[0], k=1.55, ls=(0, (2.4, 1.6)), fill=0.0, lw=0.7, z=2)
        cloud(ax, rng, mu, COND[0], m)
    T(ax, ox + 54.0, 7.5, 'dashed: radius $r_m$', c=COND[0], ha='right')
    # unseen fault: far from every class mean of the module
    fc = np.array([ox + 45.0, 38.0])
    p = rng.normal(size=(7, 2)) * 1.3 + fc
    ax.add_patch(Circle(fc, 4.4, fc='none', ec=FAULT, lw=1.0, zorder=5))
    ax.scatter(p[:, 0], p[:, 1], s=22, c=FAULT, marker='*', lw=0, zorder=6)
    T(ax, fc[0], fc[1] + 7.6, 'unseen fault', c=FAULT, w='normal')


def main():
    fig, ax = canvas(66)
    module_panel(ax, 2.0)
    shift_panel(ax, 61.5)
    radius_panel(ax, 121.0)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'figure_4.pdf')
    fig.savefig(out, dpi=DPI, facecolor='white')
    print('saved', os.path.abspath(out))


if __name__ == '__main__':
    main()
