"""Figure 5 - conformal-score CUSUM drift detector (standalone).

1 the distance of a window to a module is ranked against the module's calibration distances:
  p = (1 + number at least as far away) / (1 + calibration size) (largest p over the modules is used)
2 each p-value adds f(p) = log eps + (eps - 1) log p to the score: small p raises it, large p lowers it
3 log S_t = max(log S_{t-1}, 0) + f(p_t); an alarm is raised when the score passes log A
Two example windows are followed through the panels: a known-condition window (blue) and a
new-condition window (purple), coloured as in Figures 1-5.

Run:  python figure_5.py
Out:  ../rendered/figure_5.pdf
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, '..', 'rendered')

# ---------------------------------------------------------------- font
_FONT_DIRS = [
    os.path.expandvars(r'%LOCALAPPDATA%\Programs\MiKTeX\fonts\opentype\public\tex-gyre'),
    r'C:\ProgramData\MiKTeX\fonts\opentype\public\tex-gyre',
    '/usr/share/texmf/fonts/opentype/public/tex-gyre',
    '/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre',
]
FAMILY = 'Liberation Sans'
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
KN, NW = COND[0], COND[3]                                # known condition, new condition
EPS = 0.5

# calibration distances of one module and the two example windows
_rng = np.random.default_rng(3)
CAL = _rng.gamma(9.0, 0.5, size=200)
D_KN, D_NW = 5.0, 11.4
P_KN = (1 + np.sum(CAL >= D_KN)) / (len(CAL) + 1)
P_NW = (1 + np.sum(CAL >= D_NW)) / (len(CAL) + 1)


def f_inc(p):
    return np.log(EPS) + (EPS - 1) * np.log(p)


# ---------------------------------------------------------------- drawing helpers
def canvas(Y):
    X = WIN / U
    fig = plt.figure(figsize=(WIN, Y * U), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.axis('off')
    return fig, ax


def T(ax, x, y, s, size=S, c=INK, ha='center', va='center', w='normal', z=8, rot=0):
    ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, fontweight=w,
            linespacing=1.1, zorder=z, rotation=rot, rotation_mode='anchor')


def box(ax, x, y, w, h, fc='white', ec=INK2, lw=0.7, z=2, ls='-'):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(ax, x1, y1, x2, y2, c=INK2, lw=0.8, z=6, ms=6):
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


def waveform(n=160, seed=4, f=6, rate=0.071, ring=170):
    r = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    s = 0.25 * np.sin(2 * np.pi * f * t + 0.7) + 0.10 * r.normal(size=n)
    for t0 in np.arange(0.03, 1, rate):
        d = t - t0; m = d > 0
        s[m] += 0.9 * (0.75 + 0.25 * r.uniform()) * np.exp(-d[m] / 0.007) * np.sin(2 * np.pi * ring * d[m])
    return t, s / np.abs(s).max()


SIG = {KN: dict(f=6, rate=0.071, ring=170), NW: dict(f=14, rate=0.036, ring=300)}


def window(ax, x, y, w, h, c, seed):
    box(ax, x, y, w, h, fc='white', ec=c, lw=0.8, z=3)
    t, s = waveform(seed=seed, **SIG[c])
    ax.plot(x + 0.4 + (w - 0.8) * t, y + h / 2 + 0.36 * h * s, color=c, lw=0.35, zorder=4)


def bell(ax, x, y, c=ZC, k=0.75):
    th = np.linspace(0, np.pi, 30)
    top = [(x + 1.6 * k * np.cos(a), y + k + 1.6 * k * np.sin(a)) for a in th]
    ax.add_patch(Polygon(top + [(x - 2.4 * k, y - 1.6 * k), (x + 2.4 * k, y - 1.6 * k)], closed=True, fc=c,
                         ec='none', zorder=7))
    ax.add_patch(Circle((x, y - 2.2 * k), 0.6 * k, fc=c, ec='none', zorder=7))


# ---------------------------------------------------------------- panels
def pvalue(ax):
    panel(ax, 2, 2, 54, 66, 1, 'Conformal p-value', 'how unusual is a window for a module?')
    xa, xb, yb, dmax = 6.0, 53.0, 15.0, 12.6
    X = lambda v: xa + (xb - xa) * v / dmax
    cnt, edges = np.histogram(CAL, bins=np.linspace(0, dmax, 32))
    hs = 24.0 / cnt.max()
    for c_, e0, e1 in zip(cnt, edges[:-1], edges[1:]):
        if c_:
            far = e0 >= D_KN - 1e-9
            box(ax, X(e0), yb, X(e1) - X(e0), c_ * hs, fc=tint(KN, 0.85 if far else 0.30), ec='white',
                lw=0.3, z=3)
    ax.plot([xa, xb], [yb, yb], color=GRAY, lw=0.6, zorder=4)
    T(ax, xa + 0.4, yb + 28.6, 'calibration\ndistances', c=KN, ha='left')
    for d_, c, name, p in [(D_KN, KN, 'known', P_KN), (D_NW, NW, 'new', P_NW)]:
        ax.plot([X(d_)] * 2, [yb, 46.0], color=c, lw=1.1, zorder=5)
        ax.plot(X(d_), yb, 'o', ms=4.4, mfc=c, mec='white', mew=0.5, zorder=6)
        ha = 'center' if c == KN else 'right'
        xt = X(d_) if c == KN else X(d_) + 1.6
        T(ax, xt, 51.2, name, c=c, ha=ha)
        T(ax, xt, 48.2, f'$p={p:.2f}$' if p >= 0.01 else f'$p={p:.3f}$', c=c, ha=ha, w='normal')
    T(ax, xb, yb - 2.6, 'distance to the module', c=INK, ha='right')
    T(ax, 29.0, 7.0, 'Count distances at least as large\np = (count + 1) / (n + 1)',
      c=INK)


def increment(ax):
    panel(ax, 61, 2, 56, 66, 2, 'Score increment', 'small $p$ pushes the score up')
    T(ax, 89.0, 55.0, '$f(p)=\\log\\epsilon+(\\epsilon-1)\\log p$,   $\\epsilon=1/2$', c=INK)
    x0, x1, y0, y1 = 70.0, 113.0, 15.0, 49.0
    fmin, fmax = -1.0, 3.0
    X = lambda p: x0 + (x1 - x0) * (np.log10(p) + 3) / 3
    Y = lambda f: y0 + (y1 - y0) * (f - fmin) / (fmax - fmin)
    p = np.logspace(-3, 0, 200)
    f = f_inc(p)
    ax.fill_between(X(p), Y(0), Y(np.maximum(f, 0)), color=tint(NW, 0.18), lw=0, zorder=2)
    ax.fill_between(X(p), Y(np.minimum(f, 0)), Y(0), color=tint(KN, 0.18), lw=0, zorder=2)
    ax.plot(X(p), Y(f), color=INK, lw=1.0, zorder=4)
    ax.plot([x0, x0], [y0, y1], color=GRAY, lw=0.6, zorder=3)
    ax.plot([x0, x1], [y0, y0], color=GRAY, lw=0.6, zorder=3)
    ax.plot([x0, x1], [Y(0), Y(0)], color=INK2, lw=0.6, zorder=3)
    for k, lab in enumerate(['$10^{-3}$', '$10^{-2}$', '$10^{-1}$', '$1$']):
        xx = x0 + (x1 - x0) * k / 3
        ax.plot([xx, xx], [y0, y0 - 0.9], color=GRAY, lw=0.6, zorder=3)
        T(ax, xx, y0 - 3.0, lab, c=INK)
    T(ax, (x0 + x1) / 2, 6.6, 'p-value $p_t$ of the window', c=INK)
    for v in (0, 2):
        T(ax, x0 - 1.2, Y(v), f'{v}', c=INK, ha='right')
    T(ax, 64.8, (y0 + y1) / 2, 'increment $f(p_t)$', c=INK, rot=90)
    T(ax, 88.0, Y(2.4), 'score grows', c=NW, w='normal')
    T(ax, 103.0, Y(-0.5), 'score shrinks', c=KN, w='normal', ha='right')
    for pp, c in [(P_NW, NW), (P_KN, KN)]:
        ax.plot(X(pp), Y(f_inc(pp)), 'o', ms=5.0, mfc=c, mec='white', mew=0.6, zorder=6)
        ax.plot([X(pp)] * 2, [y0, Y(f_inc(pp))], color=c, lw=0.6, ls=(0, (1.5, 1.2)), zorder=5)


def alarm(ax):
    panel(ax, 122, 2, 55, 66, 3, 'Alarm', 'the score adds up the increments')
    T(ax, 149.5, 55.0, '$\\log S_t=\\max(\\log S_{t-1},0)+f(p_t)$', c=INK)
    x0, x1, y0, y1 = 130.0, 174.0, 15.0, 41.0
    # window strip: known condition, then a new one
    n, ion = 9, 3
    step = (x1 - x0) / n
    for k in range(n):
        window(ax, x0 + k * step + 0.25, 44.0, step - 0.5, 5.0, KN if k < ion else NW, seed=30 + k)
    xon = x0 + ion * step
    box(ax, xon, y0, x1 - xon, y1 - y0, fc=tint(NW, 0.08), ec='none', z=1)
    ax.plot([xon, xon], [y0, 49.6], color=NW, lw=0.6, ls=(0, (1.5, 1.2)), zorder=3)
    ax.plot([x0, x0, x1], [y1, y0, y0], color=GRAY, lw=0.6, zorder=3)
    # score
    r = np.random.default_rng(7)
    t = np.linspace(0, 1, 120)
    u = ion / n
    s = 0.03 * r.random(120)
    up = (t > u) & (t <= 0.64)
    s[up] += 0.90 * (t[up] - u) / (0.64 - u)
    dn = (t > 0.64) & (t <= 0.86)
    s[dn] += 0.90 * (1 - (t[dn] - 0.64) / 0.22)
    sy = y0 + 1.0 + (y1 - y0 - 2.0) * s
    ax.plot(x0 + (x1 - x0) * t, sy, color=INK, lw=1.0, zorder=4)
    ya = y0 + 0.55 * (y1 - y0)
    ax.plot([x0, x1], [ya, ya], color=ZC, lw=0.7, ls=(0, (3, 2)), zorder=3)
    T(ax, x0 + 1.0, ya + 1.8, 'threshold $\\log A$', c=ZC, ha='left')
    ia = int(np.argmax(sy > ya))
    xa = x0 + (x1 - x0) * t[ia]
    ax.plot(xa, ya, 'o', ms=4.4, mfc=ZC, mec='white', mew=0.5, zorder=6)
    T(ax, xa - 1.5, ya + 6.4, 'alarm', c=ZC, w='normal', ha='right')
    bell(ax, xa - 10.6, ya + 6.6)
    ax.plot([xa - 0.9, xa - 0.15], [ya + 4.9, ya + 1.0], color=ZC, lw=0.5, zorder=6)
    ipk = int(np.argmax(sy))
    T(ax, x0 + (x1 - x0) * t[ipk] + 1.6, sy[ipk] - 1.0, 'new module\nadded', c=NW, ha='left')
    T(ax, x0 + (x1 - x0) * 0.93, y0 + 7.4, 'back\nto 0', c=INK)
    T(ax, (x0 + x1) / 2, 11.0, 'window $t$', c=INK)
    T(ax, 126.0, (y0 + y1) / 2, 'score $\\log S_t$', c=INK, rot=90)
    T(ax, (xon + x1) / 2, 7.0, 'new condition', c=NW)
    T(ax, (x0 + xon) / 2, 7.0, 'known', c=KN)


def main():
    fig, ax = canvas(70)
    pvalue(ax)
    increment(ax)
    alarm(ax)
    for xa in (56.4, 117.4):
        arrow(ax, xa, 35.0, xa + 4.2, 35.0, c=ZC, lw=1.4, ms=8)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'figure_5.pdf')
    print(P_KN,P_NW); fig.savefig(out, dpi=DPI, facecolor='white')
    print('saved', os.path.abspath(out))


if __name__ == '__main__':
    main()
