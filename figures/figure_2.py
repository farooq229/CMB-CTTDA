"""Figure 2 - frozen FreqFault encoder, left-to-right architecture view (standalone).

Style: rounded shadowed boxes, coloured header bars, bold sans labels, serif (Latin Modern)
text inside boxes, bright-blue data-flow arrows, padlocks for frozen weights.

A vibration window x feeds two frozen transformer branches:
  time branch      : waveform cut into 6.25 ms patches -> one token per patch
  frequency branch : FFT magnitude spectrum cut into bands -> one token per band
Each branch: tokens + position -> 4 x [multi-head attention, add & norm, feed-forward,
add & norm] -> pool over tokens -> 128-D vector (h_t, h_f).
The two vectors are stacked (256-D) and scaled to unit length -> feature z.

Run:  python figure_2.py
Out:  ../rendered/figure_2.pdf
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Arc

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, '..', 'rendered')

# ---------------------------------------------------------------- fonts
_ROOTS = [
    os.path.expandvars(r'%LOCALAPPDATA%\Programs\MiKTeX\fonts\opentype\public'),
    r'C:\ProgramData\MiKTeX\fonts\opentype\public',
    '/usr/share/texmf/fonts/opentype/public',
    '/usr/share/texlive/texmf-dist/fonts/opentype/public',
]
SANS, SERIF = 'DejaVu Sans', 'DejaVu Serif'
for root in _ROOTS:
    heros = glob.glob(os.path.join(root, 'tex-gyre', 'texgyreheros-*.otf'))
    lm = glob.glob(os.path.join(root, 'lm', 'lmroman10-*.otf'))
    if heros:
        for f in heros:
            fm.fontManager.addfont(f)
        SANS = 'TeX Gyre Heros'
    if lm:
        for f in lm:
            fm.fontManager.addfont(f)
        SERIF = 'Latin Modern Roman'
    if heros:
        break

plt.rcParams.update({'font.family': SANS, 'mathtext.fontset': 'cm', 'font.size': 7,
                     'axes.linewidth': 0.6, 'pdf.fonttype': 42})
DPI = 600
WIN = 7.16                           # figure width in inches (double column)
U = 0.04                             # inches per canvas unit -> canvas is 179 units wide

# ---------------------------------------------------------------- palette (matches the overview figure)
INK = '#111111'
FLOW = '#1030ff'                     # main data-flow arrows / frames
WAVE = '#1f77b4'                     # signal traces
DOT = '#0b4dff'                      # token dots
PANEL, PANEL_E = '#ececec', '#555555'
CREAM, CREAM_E = '#f6f1e3', '#333333'
ORG, ORG_E = '#fde4bf', '#e3a21a'    # attention-type blocks
LBL, LBL_E = '#d9e6f9', '#5b7fc7'    # norm-type blocks
GRN = '#11960f'                      # time-branch header
BLU = '#1a5cff'                      # frequency-branch header
PUR, PUR_F = '#5e4a8c', '#e6dcef'    # feature z
LOCK = '#0b2a6f'


# ---------------------------------------------------------------- helpers
def canvas(Y):
    X = WIN / U
    fig = plt.figure(figsize=(WIN, Y * U), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.axis('off')
    return fig, ax


TXT = 1.18                           # global text scale; bold only for titles and decision words


def T(ax, x, y, s, size=7, c=INK, ha='center', va='center', bold=False, serif=False, z=9, rot=0):
    ax.text(x, y, s, fontsize=size * TXT, color=INK, ha=ha, va=va, fontweight='bold' if bold else 'normal',
            family=SERIF if serif else SANS, linespacing=1.1, zorder=z, rotation=rot,
            rotation_mode='anchor')


def rbox(ax, x, y, w, h, fc='white', ec=INK, lw=0.9, r=1.2, z=2, shadow=True, ls='-'):
    if shadow:
        ax.add_patch(FancyBboxPatch((x + 0.45, y - 0.45), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
                                    fc='#000000', ec='none', alpha=0.18, zorder=z - 0.5))
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw,
                       ls=ls, zorder=z)
    ax.add_patch(p)
    return p


def hbox(ax, x, y, w, h, head, hc, fc='white', hh=3.2, z=3, size=6.6):
    """Box with a coloured border and a coloured title (no banner fill)."""
    p = rbox(ax, x, y, w, h, fc=fc, ec=hc, lw=1.0, r=0.6, z=z)
    T(ax, x + w / 2, y + h - hh / 2 - 0.3, head, c=hc, size=size, z=z + 0.3, bold=True)


def arrow(ax, x1, y1, x2, y2, c=INK, lw=0.9, z=6, ms=6, ls='-'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), zorder=z,
                arrowprops=dict(arrowstyle='-|>', color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=ms))


def path(ax, pts, c=INK, lw=0.9, z=6, ms=6):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=c, lw=lw, zorder=z, solid_joinstyle='round')
    arrow(ax, xs[-2], ys[-2], xs[-1], ys[-1], c=c, lw=lw, z=z, ms=ms)


def tint(c, a):
    r = np.array(to_rgb(c))
    return tuple(1 - a * (1 - r))


def padlock(ax, x, y, s=1.0):
    """Navy padlock centred at (x, y)."""
    ax.add_patch(Arc((x, y + 0.9 * s), 2.0 * s, 2.6 * s, theta1=0, theta2=180, color=LOCK, lw=1.6 * s,
                     zorder=10))
    ax.plot([x - s, x - s], [y + 0.3 * s, y + 0.9 * s], color=LOCK, lw=1.6 * s, zorder=10)
    ax.plot([x + s, x + s], [y + 0.3 * s, y + 0.9 * s], color=LOCK, lw=1.6 * s, zorder=10)
    ax.add_patch(FancyBboxPatch((x - 1.5 * s, y - 1.6 * s), 3.0 * s, 2.2 * s,
                                boxstyle=f'round,pad=0,rounding_size={0.3 * s}', fc=LOCK, ec='none',
                                zorder=11))
    ax.add_patch(Circle((x, y - 0.35 * s), 0.32 * s, fc='white', ec='none', zorder=12))
    ax.plot([x, x], [y - 0.4 * s, y - 1.1 * s], color='white', lw=0.9 * s, zorder=12)


def vector(ax, x, y, w, h, c, n, seed, horizontal=True, z=5):
    """A feature vector drawn as n cells whose shade is the value."""
    r = np.random.default_rng(seed); v = 0.2 + 0.8 * r.random(n)
    for k in range(n):
        if horizontal:
            ax.add_patch(Rectangle((x + k * w / n, y), w / n, h, fc=tint(c, v[k]), ec='white', lw=0.35, zorder=z))
        else:
            ax.add_patch(Rectangle((x, y + h - (k + 1) * h / n), w, h / n, fc=tint(c, v[k]), ec='white',
                                   lw=0.35, zorder=z))
    ax.add_patch(Rectangle((x, y), w, h, fc='none', ec=c, lw=0.7, zorder=z + 0.1))


# ---------------------------------------------------------------- signals
def waveform(n=800, seed=4):
    r = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    s = 0.25 * np.sin(2 * np.pi * 6 * t + 0.7) + 0.10 * r.normal(size=n)
    for t0 in np.arange(0.03, 1, 0.071):
        d = t - t0; m = d > 0
        s[m] += 0.9 * (0.75 + 0.25 * r.uniform()) * np.exp(-d[m] / 0.007) * np.sin(2 * np.pi * 170 * d[m])
    return t, s / np.abs(s).max()


def spectrum(n=600, seed=2):
    r = np.random.default_rng(seed)
    f = np.linspace(0, 1, n)
    a = 0.04 + 0.03 * r.random(n)
    for f0, h in [(0.06, 1.0), (0.13, 0.75), (0.27, 0.55), (0.37, 0.45), (0.52, 0.62), (0.70, 0.35), (0.86, 0.28)]:
        a += h * np.exp(-((f - f0) / 0.006) ** 2)
    return f, a / a.max()


def draw_signal(ax, x, y, w, h, kind, lw=0.45, z=5):
    if kind == 'time':
        t, s = waveform()
        ax.plot(x + w * t, y + h / 2 + 0.42 * h * s, color=WAVE, lw=lw, zorder=z)
    else:
        f, a = spectrum()
        ax.fill_between(x + w * f, y + 0.06 * h, y + 0.06 * h + 0.86 * h * a, color=tint(WAVE, 0.3), lw=0,
                        zorder=z)
        ax.plot(x + w * f, y + 0.06 * h + 0.86 * h * a, color=WAVE, lw=lw, zorder=z + 0.1)


# ---------------------------------------------------------------- one branch
NPATCH = 5
BH = 15.0                            # height of the architecture blocks


def ablock(ax, x, yc, w, fc, ec, text, h=BH):
    rbox(ax, x, yc - h / 2, w, h, fc=fc, ec=ec, lw=0.9, r=0.8, z=4)
    T(ax, x + w / 2, yc, text, size=6.0, rot=90)
    return x + w


def branch(ax, yc, kind, hc, name, h_label, seed):
    # input representation with coloured header, cut into patches / bands
    px, pw, ph = 25.5, 25.0, 13.5; py = yc - ph / 2 - 1.4
    hbox(ax, px, py, pw, ph, name, hc, size=6.0)
    sx, sw, sy, sh = px + 0.8, pw - 1.6, py + 0.6, ph - 4.4
    draw_signal(ax, sx, sy, sw, sh, kind)
    for k in range(1, NPATCH):
        xx = sx + k * sw / NPATCH
        ax.plot([xx, xx], [sy, sy + sh], color=INK, lw=0.5, ls=(0, (1.6, 1.2)), zorder=6)
    if kind == 'time':
        x0 = sx; x1 = x0 + sw / NPATCH; yy = py - 1.4
        ax.plot([x0, x0, x1, x1], [yy + 0.7, yy, yy, yy + 0.7], color=INK, lw=0.6, zorder=6)
        T(ax, x1 + 0.8, yy - 0.2, '6.25 ms patch', ha='left', size=6.8, serif=True)
    else:
        T(ax, px + pw / 2, py - 1.7, 'FFT magnitude bands', size=6.6, serif=True)

    # tokens: cream column with blue dots (one per patch / band)
    arrow(ax, px + pw, yc, px + pw + 2.6, yc, c=FLOW)
    tx, tw, th = px + pw + 2.6, 4.2, 15.0
    rbox(ax, tx, yc - th / 2, tw, th, fc=CREAM, ec=CREAM_E, lw=0.8, r=0.5, z=4)
    for k in range(NPATCH):
        ax.add_patch(Circle((tx + tw / 2, yc + th / 2 - 1.7 - k * (th - 3.4) / (NPATCH - 1)), 0.95, fc=DOT,
                            ec='none', zorder=6))
    T(ax, tx + tw / 2, yc + th / 2 + 1.6, 'Tokens', size=6.6)

    # + positional encoding
    ox = tx + tw + 2.9
    arrow(ax, tx + tw, yc, ox - 1.2, yc, c=FLOW)
    ax.add_patch(Circle((ox, yc), 1.2, fc='white', ec=INK, lw=0.8, zorder=6))
    ax.plot([ox - 0.7, ox + 0.7], [yc, yc], color=INK, lw=0.8, zorder=7)
    ax.plot([ox, ox], [yc - 0.7, yc + 0.7], color=INK, lw=0.8, zorder=7)
    sy_ = yc - 6.4
    rbox(ax, ox - 1.9, sy_ - 1.5, 3.8, 3.0, fc=LBL, ec=LBL_E, lw=0.7, r=0.5, z=5, shadow=False)
    tt = np.linspace(-1.4, 1.4, 50); ax.plot(ox + tt, sy_ + 0.8 * np.sin(2.6 * tt), color=INK, lw=0.6, zorder=7)
    arrow(ax, ox, sy_ + 1.5, ox, yc - 1.2, ms=4.5)
    T(ax, ox + 1.9, sy_ - 3.0, 'position', size=6.4, serif=True, ha='right')

    # transformer encoder layer (x4) in a rounded gray panel
    fx0 = ox + 3.0
    arrow(ax, ox + 1.2, yc, fx0, yc, c=FLOW)
    gap = 2.3
    x = fx0 + 2.6
    ax.plot([fx0, fx0 + 1.0], [yc, yc], color=FLOW, lw=0.9, zorder=6)
    ax.plot([fx0 + 1.0, fx0 + 1.0], [yc - 4.0, yc + 4.0], color=INK, lw=0.8, zorder=6)
    for dy in (-4.0, 0.0, 4.0):
        arrow(ax, fx0 + 1.0, yc + dy, x, yc + dy, ms=4.5, lw=0.8)
    x = ablock(ax, x, yc, 6.0, ORG, ORG_E, 'Multi-head\nAttention')
    arrow(ax, x, yc, x + gap, yc); x += gap
    xn1 = x; x = ablock(ax, x, yc, 4.0, LBL, LBL_E, 'Add & Norm')
    xm1 = x + gap / 2
    arrow(ax, x, yc, x + gap, yc); x += gap
    x = ablock(ax, x, yc, 5.6, ORG, ORG_E, 'Feed-\nforward')
    arrow(ax, x, yc, x + gap, yc); x += gap
    xn2 = x; x = ablock(ax, x, yc, 4.0, LBL, LBL_E, 'Add & Norm')
    fx1 = x + 1.5
    ys = yc + BH / 2 + 1.6
    path(ax, [(fx0 + 1.0, yc + 4.0), (fx0 + 1.0, ys), (xn1 + 2.0, ys), (xn1 + 2.0, yc + BH / 2)], lw=0.8, ms=5)
    path(ax, [(xm1, yc), (xm1, ys), (xn2 + 2.0, ys), (xn2 + 2.0, yc + BH / 2)], lw=0.8, ms=5)
    fy0, fy1 = yc - BH / 2 - 1.8, yc + BH / 2 + 3.2
    rbox(ax, fx0 - 0.4, fy0, fx1 - fx0 + 0.4, fy1 - fy0, fc='white', ec=PANEL_E, lw=0.9, r=1.2, z=3)
    ax.add_patch(Circle((fx1, fy1), 2.0, fc=tint(hc, 0.25), ec=hc, lw=0.9, zorder=8))
    T(ax, fx1, fy1 - 0.05, '×4', c='white', bold=True, size=6.4)

    # pool over tokens -> branch vector
    arrow(ax, fx1, yc, fx1 + 2.0, yc, c=FLOW)
    x = ablock(ax, fx1 + 2.0, yc, 4.6, 'white', INK, 'Pool')
    arrow(ax, x, yc, x + 2.0, yc, c=FLOW)
    vx = x + 2.0
    vector(ax, vx, yc - 1.6, 8.0, 3.2, hc, 7, seed)
    T(ax, vx - 0.5, yc + (4.4 if kind == 'time' else -4.4), h_label, ha='left', size=7.2)
    return vx + 8.0


# ---------------------------------------------------------------- figure
def diamond(ax, x, y, hw, hh, l1, l2, z=4):
    from matplotlib.patches import Polygon
    pts = [(x - hw, y), (x, y + hh), (x + hw, y), (x, y - hh)]
    ax.add_patch(Polygon([(px + 0.45, py - 0.45) for px, py in pts], closed=True, fc='#000000', ec='none',
                         alpha=0.18, zorder=z - 0.5))
    ax.add_patch(Polygon(pts, closed=True, fc='#e8e8e8', ec='#333333', lw=1.0, zorder=z))
    T(ax, x, y + 2.5, l1, size=6.4, serif=True)
    T(ax, x, y - 2.3, l2, size=6.6)


def expert(ax, x, y, r=2.6):
    ax.add_patch(Circle((x, y), r, fc='white', ec='#2ca02c', lw=0.9, zorder=8))
    ax.add_patch(Circle((x, y + 0.45 * r), 0.3 * r, fc='none', ec='#2ca02c', lw=0.8, zorder=9))
    ax.add_patch(Arc((x, y - 0.55 * r), 1.1 * r, 0.9 * r, theta1=0, theta2=180, color='#2ca02c', lw=0.8,
                     zorder=9))
    ax.plot([x - 0.55 * r, x + 0.55 * r], [y - 0.55 * r, y - 0.55 * r], color='#2ca02c', lw=0.8, zorder=9)


def label(ax, x, y, s, ha='center', size=6.6, c=INK, bold=False):
    T(ax, x, y, s, bold=bold, size=size, ha=ha, c=c)


def main():
    OY = 48.5                            # encoder sits above the decision stage
    Y = 86 + OY
    fig, ax = canvas(Y)
    yt, yf = 58.5 + OY, 28.5 + OY       # centre lines of the two branches
    ym = (yt + yf) / 2

    # ============================================================ encoder (top)
    T(ax, 10.5, ym + 10.0, 'Vibration\nWindow', bold=True, size=7.4)
    ax.add_patch(Rectangle((1.5, ym - 6.5), 18.0, 13.0, fc='white', ec=FLOW, lw=1.1, zorder=3))
    draw_signal(ax, 2.2, ym - 5.8, 16.6, 11.6, 'time', lw=0.4)
    T(ax, 10.5, ym - 9.2, 'window $\\boldsymbol{x}$', size=7.4, serif=True)

    rx, ry, rw, rh = 23.0, 13.5 + OY, 110.0, 64.5
    rbox(ax, rx, ry, rw, rh, fc=PANEL, ec=PANEL_E, lw=1.1, r=2.4, z=1)
    T(ax, rx + rw / 2, ry + rh + 2.6, 'Frozen FreqFault Encoder (pretrained once, weights never updated)',
      bold=True, size=7.2)
    padlock(ax, rx + rw - 3.6, ry + rh - 3.4, s=1.0)
    padlock(ax, rx + rw - 3.6, ry + 3.6, s=1.0)

    path(ax, [(19.5, ym + 2.0), (22.0, ym + 2.0), (22.0, yt), (25.4, yt)], c=FLOW, lw=1.0)
    path(ax, [(19.5, ym - 2.0), (22.0, ym - 2.0), (22.0, yf), (25.4, yf)], c=FLOW, lw=1.0)

    xe = branch(ax, yt, 'time', GRN, 'Time Branch', r'$h_\mathrm{t}\in\mathbb{R}^{128}$', 11)
    branch(ax, yf, 'freq', BLU, 'Frequency Branch', r'$h_\mathrm{f}\in\mathbb{R}^{128}$', 12)

    cx, cw = xe + 3.2, 3.4; ch = 22.0; cy = ym - ch / 2
    vector(ax, cx, ym, cw, ch / 2, GRN, 7, 11, horizontal=False)
    vector(ax, cx, cy, cw, ch / 2, BLU, 7, 12, horizontal=False)
    path(ax, [(xe, yt), (xe + 1.6, yt), (xe + 1.6, ym + ch / 4), (cx, ym + ch / 4)], c=FLOW, lw=0.9, ms=5)
    path(ax, [(xe, yf), (xe + 1.6, yf), (xe + 1.6, ym - ch / 4), (cx, ym - ch / 4)], c=FLOW, lw=0.9, ms=5)
    T(ax, cx - 0.2, cy + ch + 2.3, 'Stack', ha='left', size=6.6)
    T(ax, cx + cw + 0.8, cy + 1.4, r'$\mathbb{R}^{256}$', ha='left', size=7.2)

    ur = 4.2; ux = cx + cw + 2.4 + ur
    arrow(ax, cx + cw, ym, ux - ur, ym, c=FLOW)
    ax.add_patch(Circle((ux, ym), ur, fc='white', ec=INK, lw=0.7, ls=(0, (2.0, 1.4)), zorder=4))
    for ang, ln in ((40, 1.55), (-35, 0.45), (150, 0.6)):
        a = np.radians(ang); d = np.array([np.cos(a), np.sin(a)])
        ax.plot(ux + ur * ln * d[0], ym + ur * ln * d[1], 'o', ms=2.0, mfc='white', mec=DOT, mew=0.6, zorder=6)
        ax.plot([ux + ur * ln * d[0], ux + ur * d[0]], [ym + ur * ln * d[1], ym + ur * d[1]], color='#888888',
                lw=0.5, ls=(0, (1.2, 0.9)), zorder=5)
        ax.plot(ux + ur * d[0], ym + ur * d[1], 'o', ms=3.0, color=DOT, zorder=7)
    ax.plot(ux, ym, 'o', color=INK, ms=1.2, zorder=6)
    T(ax, ux, ym + ur + 2.9, 'Scale to\nlength 1', size=6.6)

    # feature z
    zx, zw, zh = rx + rw + 3.0, 177.8 - (rx + rw + 3.0), 20.0
    arrow(ax, ux + ur, ym, zx, ym, c=FLOW, lw=1.1)
    hbox(ax, zx, ym - zh / 2, zw, zh, 'Feature $\\boldsymbol{z}$', PUR, fc=PUR_F, size=6.8)
    vector(ax, zx + 2.5, ym - 3.9, 13.0, 3.8, PUR, 12, 7)
    T(ax, zx + 28.5, ym + 0.6, r'$z\in\mathbb{R}^{256}$', size=8.8)
    T(ax, zx + 28.5, ym - 5.4, r'$\Vert z\Vert_2=1$', size=8.8)

    # model sizes (right column, above z)
    T(ax, zx + zw / 2, ry + rh + 2.6, 'FreqFault Sizes', bold=True, size=7.2)
    sizes = [('base', '1.67 M, 256-D (used)', True), ('small', '0.94 M, 192-D', False),
             ('tiny', '0.42 M, 128-D', False)]
    for k, (n_, p_, used) in enumerate(sizes):
        yy = ry + rh - 4.5 - k * 6.6
        rbox(ax, zx, yy - 2.6, zw, 5.2, fc=ORG if used else 'white', ec=ORG_E if used else '#888888',
             lw=1.0 if used else 0.7, r=0.8, z=3, shadow=used)
        T(ax, zx + 2.0, yy, n_, ha='left', size=6.8)
        T(ax, zx + 10.5, yy, p_, ha='left', size=7, serif=True)
    T(ax, zx + zw / 2, ry + rh - 4.5 - 2 * 6.6 - 5.0, 'parameters, feature size', size=6.6, serif=True)

    # ============================================================ decision stage (bottom)
    yu, yl, yb, ybus, yret = 48.5, 31.5, 12.0, 59.0, 2.5

    # condition bank
    bx, bw, by0, by1 = 2.0, 26.0, 7.0, 56.0
    hbox(ax, bx, by0, bw, by1 - by0, 'Condition Bank', GRN, size=6.8)
    rng = np.random.default_rng(3)
    for (mx, my), col in zip([(-4.5, 2.5), (4.5, 3.0), (0.0, -3.5)], ['#d62728', '#2ca02c', '#9467bd']):
        pts = rng.normal(0, 0.8, (10, 2))
        ax.scatter(bx + bw / 2 + mx + pts[:, 0], 38.0 + my + pts[:, 1], s=11, color=col, zorder=7, lw=0)
        ax.plot(bx + bw / 2 + mx, 38.0 + my, marker='x', ms=4.0, mew=1.1, color=INK, zorder=8)
    T(ax, bx + bw / 2, 27.0, 'module $m$ = one\noperating condition', size=6.6, serif=True)
    T(ax, bx + bw / 2, 19.0, r'$\mu_{m,c},\ \ \Sigma$ (shared)', size=7.2)
    T(ax, bx + bw / 2, 12.5, r'radius $r_m$', size=7.6)

    # z enters the bank (bus between encoder and decision stage)
    zc = zx + zw / 2
    ax.plot([zc, zc, bx + bw / 2], [ym - zh / 2, ybus, ybus], color=FLOW, lw=1.1, zorder=6)
    arrow(ax, bx + bw / 2, ybus, bx + bw / 2, by1, c=FLOW, lw=1.1)
    T(ax, 90.0, ybus - 1.9, '$\\boldsymbol{z}$ of every window', size=6.6, serif=True)

    # likelihood router -> diagnosis
    rxx, rww = 31.5, 36.0
    arrow(ax, bx + bw, yu, rxx, yu, c=FLOW)
    hbox(ax, rxx, yu - 7, rww, 14, 'Likelihood Router', BLU, fc=LBL, size=6.6)
    T(ax, rxx + rww / 2, yu - 2.8, r'$p(c\,|\,z)=\sum_m w_m(z)\,p_m(c\,|\,z)$', size=6.6)
    arrow(ax, rxx + rww, yu, rxx + rww + 17, yu, c=FLOW, lw=1.2)
    label(ax, rxx + rww + 8.5, yu + 2.0, 'Diagnosis', bold=True)
    T(ax, rxx + rww + 18, yu, r'$\hat{y}=\arg\max_c\,p(c\,|\,z)$', size=7.6, ha='left')

    # conformal score -> drift test
    arrow(ax, bx + bw, yl, rxx, yl, c=INK)
    hbox(ax, rxx, yl - 7, rww, 14, 'Conformal Score', BLU, fc=LBL, size=6.6)
    T(ax, rxx + rww / 2, yl - 1.0, r'$p(x)=\max_m p_m(x)$', size=7.2)
    T(ax, rxx + rww / 2, yl - 5.0, r'CUSUM $\log S_t$', size=7.2)

    d1x, d2x, hw, hh = 86.5, 129.0, 14.0, 10.0
    arrow(ax, rxx + rww, yl, d1x - hw, yl)
    diamond(ax, d1x, yl, hw, hh, 'Drift alarm?', r'$\log S_t>\log A$')
    arrow(ax, d1x + hw, yl, d2x - hw, yl)
    label(ax, (d1x + d2x) / 2, yl + 2.0, 'NO', bold=True)
    T(ax, (d1x + d2x) / 2, yl - 2.2, 'steady state', size=6.4, serif=True)
    diamond(ax, d2x, yl, hw, hh, 'Novel window?', r'$d_m>r_m\ \forall m$')

    # YES (drift) -> active labelling -> new module
    arrow(ax, d1x, yl - hh, d1x, yb + 5.0)
    label(ax, d1x + 1.6, (yl - hh + yb + 5.0) / 2, 'YES', ha='left', bold=True)
    ax_, aw = d1x - 15.0, 30.0
    rbox(ax, ax_, yb - 5.0, aw, 10.0, fc=ORG, ec=ORG_E, lw=1.0, r=0.8, z=4)
    T(ax, d1x, yb + 2.1, 'Active Labelling', bold=True, size=6.8)
    T(ax, d1x, yb - 2.2, 'Up to 2C queries', size=6.4, serif=True)
    expert(ax, ax_ + aw + 7.0, yb)
    arrow(ax, ax_ + aw + 4.4, yb, ax_ + aw, yb, ls=(0, (2.2, 1.4)), lw=0.9)
    arrow(ax, ax_, yb, bx + bw, yb, ls=(0, (2.2, 1.4)), lw=0.9)
    label(ax, (ax_ + bx + bw) / 2, yb + 2.0, 'New module $M{+}1$')
    T(ax, (ax_ + bx + bw) / 2, yb - 2.2, 'mean shift compensation', size=6.4, serif=True)

    # NO (novel) -> known condition
    kx, kw = d2x + 4.0, 28.0
    path(ax, [(d2x, yl + hh), (d2x, yu + 1.5), (kx, yu + 1.5)])
    label(ax, d2x - 1.2, yl + hh + 2.4, 'NO', ha='right', bold=True)
    rbox(ax, kx, yu - 3.5, kw, 10.0, fc='white', ec=INK, lw=0.9, r=0.8, z=4)
    T(ax, kx + kw / 2, yu + 3.6, 'Known Condition', bold=True, size=6.6)
    T(ax, kx + kw / 2, yu - 0.8, 'bank unchanged', size=6.4, serif=True)

    # YES (novel) -> fault candidates -> expert -> new class F
    fx = d2x + hw + 8.0; fw = 177.8 - fx
    arrow(ax, d2x + hw, yl, fx, yl)
    label(ax, (d2x + hw + fx) / 2, yl + 2.0, 'YES', bold=True)
    rbox(ax, fx, yl - 7.5, fw, 15.0, fc=PUR_F, ec=PUR, lw=1.1, r=1.0, z=4)
    T(ax, fx + fw / 2, yl + 3.8, 'Fault Candidates', bold=True, size=6.6)
    T(ax, fx + fw / 2, yl - 0.4, r'$n_\mathrm{fault}=12$', size=7.4)
    T(ax, fx + fw / 2, yl - 4.4, 'top cluster queried', size=6.6, serif=True)
    ex = fx + fw / 2
    arrow(ax, ex, yl - 7.5, ex, yb + 2.6, lw=0.9)
    expert(ax, ex, yb)
    label(ax, ex + 3.4, yb + 2.6, 'Expert\nconfirms', ha='left', size=6.2)
    ax.plot([ex, ex, bx + bw / 2], [yb - 2.6, yret, yret], color=INK, lw=0.9, ls=(0, (2.2, 1.4)), zorder=6)
    arrow(ax, bx + bw / 2, yret, bx + bw / 2, by0, ls=(0, (2.2, 1.4)), lw=0.9)
    label(ax, (ax_ + aw + ex) / 2, yret + 1.9, 'Unseen fault class $F$ added to every module', size=6.4)

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'figure_2.pdf')
    fig.savefig(out, dpi=DPI, facecolor='white')
    if os.environ.get('FIG2_PREVIEW'):
        fig.savefig(os.environ['FIG2_PREVIEW'], dpi=200, facecolor='white')
    print('saved', os.path.normpath(out))
    plt.close(fig)


if __name__ == '__main__':
    main()
