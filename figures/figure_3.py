"""Figure 3 - scoring, routing and novelty test (standalone).

1 each module scores the feature z by its distance to every class mean (one shared covariance)
2 the likelihood router turns the module log-likelihoods into weights w_m (softmax, tau = 16)
3 the weighted class posteriors give the diagnosis; the distance to a module is compared with
  its robust radius r_m, and a window outside every radius is novel
Colours as in Figures 1-3.

Run:  python figure_3.py
Out:  ../rendered/figure_3.pdf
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
COND = ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6']      # modules / conditions (Figure 1)
FILL = ['#dbe8f8', '#fbe1d6', '#d4f1e5', '#e3defa']
FAULT = '#b4177a'
ZC = '#334155'                                           # feature z (Figure 2)
PANEL = '#fbfbfa'
MK = ['o', 's', '^']                                     # healthy, inner race, outer race
NAMES = ['healthy', 'inner race', 'outer race']

# worked example used in all three panels
LOGLIK = np.array([-1.0, -20.0, -37.0, -31.0])           # l_m(z)
TAU = 16.0
W = np.exp(LOGLIK / TAU); W /= W.sum()                   # router weights
PM = np.array([[0.90, 0.06, 0.04],                       # p_m(c | z), one row per module
               [0.70, 0.20, 0.10],
               [0.30, 0.40, 0.30],
               [0.60, 0.30, 0.10]])


# ---------------------------------------------------------------- drawing helpers
def canvas(Y):
    X = WIN / U
    fig = plt.figure(figsize=(WIN, Y * U), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.axis('off')
    return fig, ax


def T(ax, x, y, s, size=S, c=INK, ha='center', va='center', w='normal', z=7, rot=0):
    ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, fontweight=w,
            linespacing=1.1, zorder=z, rotation=rot, rotation_mode='anchor')


def box(ax, x, y, w, h, fc='white', ec=INK2, lw=0.7, z=2, shadow=False, ls='-'):
    if shadow:
        ax.add_patch(Rectangle((x + 0.5, y - 0.5), w, h, fc='#000000', ec='none', alpha=0.12, zorder=z - 0.5))
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(ax, x1, y1, x2, y2, c=INK2, lw=0.8, z=5, ms=6):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), zorder=z,
                arrowprops=dict(arrowstyle='-|>', color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=ms))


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


# ---------------------------------------------------------------- panels
def scores(ax):
    panel(ax, 2, 2, 54, 66, 1, 'Module scores', 'distance from $z$ to each class mean')
    # the other modules do the same, stacked behind
    for k, o in [(2, 3.0), (1, 1.5)]:
        box(ax, 5.0 + o, 6.0 + o, 46.0, 49.0, fc=FILL[k], ec=COND[k], lw=0.8, z=1 + 0.1 * (3 - k))
    box(ax, 5.0, 6.0, 46.0, 49.0, fc='white', ec=COND[0], lw=1.0, z=2)
    T(ax, 7.0, 51.6, 'module $M_1$', size=M, c=COND[0], ha='left', w='normal')
    T(ax, 49.6, 51.6, '$M_2, M_3, \\ldots$ alike', c=INK, ha='right')
    means = [(14.5, 20.0), (40.5, 23.0), (24.0, 41.0)]
    z = (23.0, 26.5)
    for (mx, my), m in zip(means, MK):
        ax.add_patch(Ellipse((mx, my), 15.0, 7.6, angle=28, fc=tint(COND[0], 0.18), ec=COND[0], lw=0.7,
                             zorder=3))
        ax.plot(mx, my, marker=m, ms=4.6, mfc=COND[0], mec='white', mew=0.4, zorder=5)
    near = int(np.argmin([np.hypot(mx - z[0], my - z[1]) for mx, my in means]))
    for k, ((mx, my), lab) in enumerate(zip(means, ['$d_1$', '$d_2$', '$d_3$'])):
        ax.plot([z[0], mx], [z[1], my], color=INK if k == near else GRAY, lw=1.0 if k == near else 0.7,
                ls='-' if k == near else (0, (2.0, 1.4)), zorder=4)
        dx, dy = mx - z[0], my - z[1]; n = np.hypot(dx, dy)
        T(ax, (z[0] + mx) / 2 - 2.4 * dy / n * (-1 if k == near else 1), (z[1] + my) / 2 + 2.4 * dx / n * (-1 if k == near else 1), lab,
          c=INK if k == near else INK2)
    ax.plot(*z, 'o', ms=5.0, mfc=ZC, mec='white', mew=0.5, zorder=6)
    T(ax, z[0] - 1.6, z[1] + 2.0, '$z$', size=M, c=ZC, ha='right')
    T(ax, 28.0, 12.2, 'nearest mean = highest class score', c=INK)
    T(ax, 28.0, 8.8, 'same ellipse shape: one shared $\\Sigma$', c=INK)


def router(ax):
    panel(ax, 61, 2, 56, 66, 2, 'Likelihood router', 'the best-fitting module gets most weight')
    xs = [69.0 + 11.5 * k for k in range(4)]
    bw = 7.0
    # module log-likelihoods, hanging below zero
    T(ax, 89.0, 55.8, 'how well each module explains $z$:  $\\ell_m(z)$', c=INK)
    y0, sc = 49.5, 0.38
    ax.plot([66.0, 114.0], [y0, y0], color=GRAY, lw=0.6, zorder=3)
    for k, x in enumerate(xs):
        T(ax, x + bw / 2, y0 + 2.4, f'$M_{k + 1}$', size=M, c=COND[k])
        h = -LOGLIK[k] * sc
        box(ax, x, y0 - h, bw, h, fc=COND[k], ec='none', z=4)
        T(ax, x + bw / 2, y0 - h - 1.9, f'{LOGLIK[k]:.0f}', c=INK)
    # softmax
    arrow(ax, 66.4, 31.0, 66.4, 24.6, c=INK2, lw=1.0, ms=7)
    T(ax, 68.6, 29.2, 'softmax$(\\ell_m/\\tau)$,  $\\tau=16$', c=INK, ha='left')
    T(ax, 68.6, 25.6, 'router weight $w_m$, sums to 1', c=INK, ha='left')
    # router weights
    y1, sc1 = 6.5, 16.0
    ax.plot([66.0, 114.0], [y1, y1], color=GRAY, lw=0.6, zorder=3)
    for k, x in enumerate(xs):
        h = W[k] * sc1
        box(ax, x, y1, bw, h, fc=COND[k], ec='none', z=4)
        T(ax, x + bw / 2, y1 + h + 1.8, f'{W[k]:.2f}', c=INK, w='normal' if k == 0 else 'normal')
        T(ax, x + bw / 2, y1 - 2.0, f'$M_{k + 1}$', c=COND[k])


def diagnosis(ax):
    panel(ax, 122, 2, 55, 66, 3, 'Diagnosis and novelty', 'mix the modules, then check the radius')
    # mixture of the module posteriors: each bar is built from the modules' shares
    T(ax, 149.5, 55.6, '$p(c\\,|\\,z)=\\sum_m w_m\\,p_m(c\\,|\\,z)$', c=INK)
    x0, sc = 142.0, 22.0
    contrib = W[:, None] * PM                            # module m, class c
    for c in range(3):
        yr = 50.5 - 5.0 * c
        ax.plot(126.0, yr, marker=MK[c], ms=4.0, mfc=INK, mec='white', mew=0.3, zorder=5)
        T(ax, 128.0, yr, NAMES[c], c=INK, ha='left')
        x = x0
        for m in range(4):
            wdt = contrib[m, c] * sc
            box(ax, x, yr - 1.7, wdt, 3.4, fc=COND[m], ec='white', lw=0.3, z=4)
            x += wdt
        win = c == int(np.argmax(contrib.sum(0)))
        if win:
            T(ax, x + 1.2, yr, 'diagnosis', c=INK, ha='left', w='normal')
    T(ax, 149.5, 36.0, 'segment colour = module that voted', c=INK)
    ax.plot([125.0, 174.0], [34.0, 34.0], color=LG, lw=0.8, zorder=2)
    # novelty test against the robust radius of a module
    T(ax, 149.5, 30.6, 'is $z$ inside the radius $r_m$ of a module?', c=INK)
    r = np.random.default_rng(3)
    d = r.gamma(9.0, 0.5, size=400)
    med = np.median(d); mad = np.median(np.abs(d - med))
    rad = med + 3 * 1.4826 * mad
    dmax = 13.0
    xa, xb, yb = 126.0, 174.0, 10.0
    X = lambda v: xa + (xb - xa) * v / dmax
    cnt, edges = np.histogram(d, bins=np.linspace(0, dmax, 40))
    hs = 15.0 / cnt.max()
    for c_, e0, e1 in zip(cnt, edges[:-1], edges[1:]):
        if c_:
            box(ax, X(e0), yb, X(e1) - X(e0), c_ * hs, fc=tint(COND[0], 0.45), ec='white', lw=0.3, z=3)
    ax.plot([xa, xb], [yb, yb], color=GRAY, lw=0.6, zorder=3)
    ax.plot([X(rad)] * 2, [yb, 27.2], color=COND[0], lw=0.9, ls=(0, (3, 2)), zorder=4)
    T(ax, X(rad) + 0.8, 26.4, '$r_m$', size=M, c=COND[0], ha='left')
    T(ax, 126.0, 21.0, 'windows\n$M_1$ owns', c=COND[0], ha='left')
    zk, zn = 4.6, 11.3
    ax.plot(X(zk), yb, 'o', ms=4.6, mfc=ZC, mec='white', mew=0.5, zorder=6)
    T(ax, X(zk), 6.4, 'inside: known', c=INK)
    ax.plot(X(zn), yb, marker='*', ms=7.5, mfc=FAULT, mec='white', mew=0.4, zorder=6)
    T(ax, X(zn), 5.6, 'outside every\n$r_m$: novel', c=FAULT)
    arrow(ax, xb - 1.0, yb, xb + 0.8, yb, c=GRAY, lw=0.6, ms=5)
    T(ax, xb + 0.8, yb + 3.4, 'distance $d_m(z)$', c=INK, ha='right')


def main():
    fig, ax = canvas(70)
    scores(ax)
    router(ax)
    diagnosis(ax)
    for xa in (56.4, 117.4):
        arrow(ax, xa, 35.0, xa + 4.2, 35.0, c=ZC, lw=1.4, ms=8)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'figure_3.pdf')
    fig.savefig(out, dpi=DPI, facecolor='white')
    print('saved', os.path.abspath(out))


if __name__ == '__main__':
    main()
