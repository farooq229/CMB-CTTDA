"""Figure 1 - problem setting (standalone).

(a) Operating conditions change over time and recur. The vibration snippets follow the real
    operating point (impact rate ~ shaft speed, amplitude ~ load); an unseen fault appears
    part-way through condition 3. Only condition 1 carries class labels.
(b) Feature space under each condition, aligned below its timeline segment. The decision
    boundaries learned on condition 1 stay fixed while the classes drift away from their
    condition-1 positions (dashed), so samples fall in the wrong region (ringed) and the
    unseen fault is absorbed into a known class.

Run:  python figure_1.py
Out:  ../rendered/figure_1.pdf
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, Ellipse, FancyArrow, FancyBboxPatch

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
S, M, L = 7.0, 8.0, 9.0
FS = 7.2
plt.rcParams.update({'font.family': FAMILY, 'mathtext.fontset': 'stixsans', 'font.size': M,
                     'axes.linewidth': 0.6, 'pdf.fonttype': 42})
DPI = 600
WIN = 7.16          # figure width in inches (double column)
U = 0.04            # inches per canvas unit -> canvas is 179 units wide
INK, INK2, GRAY, LG = '#1b1b1a', '#4d4c49', '#a5a49e', '#e4e3de'
COND = ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6']
FILL = ['#dbe8f8', '#fbe1d6', '#d4f1e5', '#e3defa']
FAULT = '#b4177a'
HALO = '#f4c4c4'      # light red behind misclassified samples
MK = ['o', 's', '^']

# operating points (rpm, torque N·m, radial force kN) of the four conditions
OP = [(1500, 0.7, 1.0), (900, 0.7, 1.0), (1500, 0.1, 1.0), (1500, 0.7, 0.4)]

# timeline geometry: six segments; the feature panels sit under segments 1-4
X0, SW = 2.5, 29.2
CW = SW - 2.0

# feature space: condition-1 class means, within-class spread, per-condition drift
BASE = np.array([[-0.45, -0.33], [0.45, -0.30], [0.0, 0.43]])
SPREAD = np.array([[0.12, 0.03], [0.03, 0.10]])


def _moved(deg, scale=1.0, trans=(0.0, 0.0)):
    """Condition shift = rotation + scaling + translation of the whole class layout:
    the classes stay separable, but they no longer sit where condition 1 put them."""
    t = np.radians(deg); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return scale * BASE @ R.T + np.array(trans) - BASE


SHIFT = [np.zeros((3, 2)), _moved(48, 0.95, (0.05, 0.05)), _moved(-50, 1.0, (0.0, 0.05)),
         _moved(22, 0.9, (0.22, 0.18))]
FAULT_C = np.array([0.62, -0.08])       # unseen-fault cluster (condition 3), inside a known region


# ---------------------------------------------------------------- drawing helpers
def canvas(Y):
    X = WIN / U
    fig = plt.figure(figsize=(WIN, Y * U), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.axis('off')
    fig._XY = (X, Y)
    return fig, ax


def inset(fig, x, y, w, h):
    X, Y = fig._XY
    a = fig.add_axes([x / X, y / Y, w / X, h / Y])
    a.set_xticks([]); a.set_yticks([])
    return a


def T(ax, x, y, s, size=S, c=INK, ha='center', va='center', w='normal', st='normal', z=6):
    ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, fontweight=w, fontstyle=st,
            linespacing=1.15, zorder=z)


def rbox(ax, x, y, w, h, fc='white', ec=INK2, lw=0.7, r=1.0, z=2, shadow=False, ls='-'):
    if shadow:
        ax.add_patch(FancyBboxPatch((x + 0.55, y - 0.55), w, h, boxstyle='square,pad=0',
                                    fc='#000000', ec='none', alpha=0.13, zorder=z - 0.5))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0',
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def barrow(ax, x1, y1, x2, y2, fc=INK2, wd=1.1, z=4):
    ax.add_patch(FancyArrow(x1, y1, x2 - x1, y2 - y1, width=wd, head_width=wd * 2.6, head_length=wd * 1.9,
                            length_includes_head=True, fc=fc, ec='none', zorder=z))


def panel_letter(ax, x, y, s):
    T(ax, x, y, s, size=L + 1, ha='left', w='normal')


# ---------------------------------------------------------------- vibration snippets
def vibration(rpm, force, seed, n=700, fault_from=None):
    """Synthetic bearing vibration: shaft harmonics + noise + periodic impacts.
    Impact rate scales with shaft speed and impact amplitude with radial load, so the
    snippets differ visibly between operating conditions."""
    r = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    fr = 6.0 * rpm / 1500
    s = 0.22 * np.sin(2 * np.pi * fr * t + r.uniform(0, 6)) + 0.10 * r.normal(size=n)
    per = 0.075 * 1500 / rpm
    amp = 0.35 + 0.55 * force
    for t0 in np.arange(r.uniform(0, per), 1, per):
        d = t - t0; m = d > 0
        s[m] += amp * (0.75 + 0.25 * r.uniform()) * np.exp(-d[m] / 0.007) * np.sin(2 * np.pi * 170 * d[m])
    f = np.zeros(n)
    if fault_from is not None:                       # second impact train of the unseen fault
        for t0 in np.arange(fault_from, 1, 0.031):
            d = t - t0; m = d > 0
            f[m] += 0.95 * np.exp(-d[m] / 0.006) * np.sin(2 * np.pi * 230 * d[m])
    return t, s, f


def draw_vibration(ax, x0, y0, w, h, ci, fault=False):
    rpm, _, force = OP[ci]
    t, s, f = vibration(rpm, force, seed=10 + ci, fault_from=0.48 if fault else None)
    y = (s + f) / 1.25                                # common scale: amplitudes comparable across panels
    X = x0 + w * t; Y = y0 + h / 2 * np.clip(y, -1, 1)
    if fault:
        k = np.searchsorted(t, 0.48)
        ax.plot(X[:k + 1], Y[:k + 1], color=COND[ci], lw=0.45, zorder=4)
        ax.plot(X[k:], Y[k:], color=FAULT, lw=0.5, zorder=4)
    else:
        ax.plot(X, Y, color=COND[ci], lw=0.45, zorder=4)


# ---------------------------------------------------------------- feature-space panels
def voronoi_edges(P, lim=1.2):
    """Edges of the nearest-mean partition of three points (acute triangle)."""
    A, B, C = P
    d = 2 * (A[0] * (B[1] - C[1]) + B[0] * (C[1] - A[1]) + C[0] * (A[1] - B[1]))
    ux = ((A @ A) * (B[1] - C[1]) + (B @ B) * (C[1] - A[1]) + (C @ C) * (A[1] - B[1])) / d
    uy = ((A @ A) * (C[0] - B[0]) + (B @ B) * (A[0] - C[0]) + (C @ C) * (B[0] - A[0])) / d
    c = np.array([ux, uy]); edges = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        v = (P[i] + P[j]) / 2 - c; v /= np.linalg.norm(v)
        edges.append((c, c + 3 * lim * v))
    return edges


def cov_ellipse(a, centre, color, k=2.0, **kw):
    C = SPREAD.T @ SPREAD
    w, v = np.linalg.eigh(C)
    a.add_patch(Ellipse(centre, 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]),
                        angle=np.degrees(np.arctan2(v[1, 1], v[0, 1])), fc='none', color=color, **kw))


def feature_panel(fig, x, y, d, ci):
    a = inset(fig, x, y, d, d)
    lim = 1.08
    a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect('equal')
    a.set_facecolor('#fbfbfa')
    for s in a.spines.values():
        s.set_color(COND[ci]); s.set_linewidth(0.9)

    for p, q in voronoi_edges(BASE):                 # fixed condition-1 decision boundaries
        a.plot([p[0], q[0]], [p[1], q[1]], color=GRAY, lw=0.8, zorder=1)

    r = np.random.default_rng(ci + 3)
    means = BASE + SHIFT[ci]
    wrong = 0; total = 0
    for k in range(3):
        if ci > 0:                                    # where the class sat in condition 1
            cov_ellipse(a, BASE[k], COND[0], lw=0.6, ls=(0, (2.2, 1.6)), zorder=2, alpha=0.9)
            a.annotate('', xy=means[k], xytext=BASE[k], zorder=5,
                       arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.6, mutation_scale=5,
                                       shrinkA=0, shrinkB=0))
        p = means[k] + r.normal(size=(24, 2)) @ SPREAD
        pred = np.argmin(((p[:, None, :] - BASE[None]) ** 2).sum(-1), axis=1)
        bad = pred != k
        wrong += bad.sum(); total += len(p)
        a.scatter(p[:, 0], p[:, 1], s=4.5, color=COND[ci], marker=MK[k], alpha=0.9, lw=0, zorder=3)
        a.scatter(p[bad, 0], p[bad, 1], s=34, color=HALO, lw=0, zorder=2.5)
    if ci == 2:                                       # unseen fault, absorbed by a known region
        p = FAULT_C + r.normal(size=(14, 2)) * 0.07
        a.scatter(p[:, 0], p[:, 1], s=34, color=HALO, lw=0, zorder=2.5)      # absorbed = misclassified
        a.scatter(p[:, 0], p[:, 1], s=16, color=FAULT, marker='*', lw=0, zorder=4)
        a.add_patch(Circle(FAULT_C, 0.27, fc='none', ec=FAULT, lw=0.9, zorder=5))
    return wrong / total


# ---------------------------------------------------------------- figure
def main():
    Y = 93
    fig, ax = canvas(Y)

    # (a) timeline of operating conditions --------------------------------------
    panel_letter(ax, X0, 89.8, 'a')
    T(ax, X0 + 4.2, 89.8, 'Initial labels are provided at commissioning. Later conditions may trigger expert queries.',
      size=L, ha='left', w='normal')
    segs = [0, 1, 2, 3, 0, 1]
    yb, hb = 57.0, 25.0
    for i, c in enumerate(segs):
        x = X0 + i * SW
        rbox(ax, x, yb, CW, hb, fc=FILL[c], ec=COND[c], lw=0.8, r=1.5, shadow=True)
        T(ax, x + CW / 2, yb + hb - 3.2, f'Condition {c + 1}', size=M, w='normal')
        if i < 4:
            rpm, tq, fk = OP[c]
            T(ax, x + CW / 2, yb + hb - 8.6, f'{rpm} rpm\n{tq} N·m, {fk:g} kN', size=FS, c=INK)
        else:
            T(ax, x + CW / 2, yb + hb - 7.6, 'recurs', size=FS, c=INK, st='italic')
        rbox(ax, x + 1.5, yb + 1.5, CW - 3.0, 11.2, fc='white', ec='none', r=0.8, z=3)
        draw_vibration(ax, x + 2.4, yb + 7.1, CW - 4.8, 9.6, c, fault=(i == 2))
    # unseen-fault marker on condition 3
    xs = X0 + 2 * SW + 2.4 + 0.48 * (CW - 4.8)      # where the magenta part of the waveform starts
    ax.plot(xs, yb + hb + 2.7, marker='*', color=FAULT, ms=6.5, mew=0, ls='none', zorder=8)
    T(ax, xs + 2.2, yb + hb + 2.6, 'unseen fault appears', c=FAULT, size=FS, w='normal', ha='left')

    # time axis
    ya = 53.0
    barrow(ax, X0, ya, 170.5, ya, fc=INK2, wd=0.5)
    T(ax, 171.6, ya, 'time', c=INK, ha='left', st='italic', size=FS)

    # label availability: class symbols for condition 1, question marks afterwards
    yl = 46.6
    for i in range(6):
        xc = X0 + i * SW + CW / 2
        if i == 0:
            rbox(ax, xc - 11.5, yl - 2.5, 23, 5.0, fc=COND[0], ec=COND[0], lw=0.6, r=2.4, z=3)
            for j, m in enumerate(MK):
                ax.plot(xc - 9.4 + j * 2.8, yl, marker=m, color='white', ms=3.0, mew=0, ls='none', zorder=5)
            T(ax, xc - 1.6, yl, 'labelled', c='white', size=FS, w='normal', ha='left')
        else:
            rbox(ax, xc - 8.0, yl - 2.5, 16, 5.0, fc='white', ec=GRAY, lw=0.6, r=2.4, z=3)
            T(ax, xc, yl - 0.1, '?   ?   ?', c=INK, size=FS + 0.6, w='normal')

    # (b) feature space under conditions 1-4 ------------------------------------
    panel_letter(ax, X0, 38.8, 'b')
    T(ax, X0 + 4.2, 38.8, 'Same classes, shifted features: the condition-1 model breaks',
      size=L, ha='left', w='normal')
    d = CW; yp = 2.6
    for ci in range(4):
        x = X0 + ci * SW
        err = feature_panel(fig, x, yp, d, ci)
        print(f'condition {ci + 1}: {100 * err:.0f}% of known-class samples misclassified')
        T(ax, x + CW / 2, yp + d + 2.8, f'Condition {ci + 1}', c=COND[ci], w='normal', size=FS)

    # legend under the two recurrence columns: two columns x four rows on one shared grid,
    # centred vertically on the feature panels
    lx = X0 + 4 * SW + 1.0
    lx2 = lx + 26.0
    rows = yp + d / 2 + 7.2 * np.array([1.5, 0.5, -0.5, -1.5])
    left = [('o', INK2, 'healthy'), ('s', INK2, 'inner-race fault'), ('^', INK2, 'outer-race fault'),
            ('*', FAULT, 'unseen fault')]
    for yy, (m, c, t) in zip(rows, left):
        ax.plot(lx + 1.7, yy, marker=m, color=c, ms=3.6 if m != '*' else 5.4, mew=0, ls='none')
        T(ax, lx + 4.8, yy, t, ha='left', c=c, size=FS)
    yy = rows[0]
    ax.plot([lx2, lx2 + 3.4], [yy, yy], color=GRAY, lw=0.8)
    T(ax, lx2 + 4.8, yy, 'condition-1 boundary', ha='left', c=INK, size=FS)
    yy = rows[1]
    ax.add_patch(Ellipse((lx2 + 1.7, yy), 3.6, 2.4, fc='none', ec=COND[0], lw=0.6, ls=(0, (2.2, 1.6))))
    T(ax, lx2 + 4.8, yy, 'condition-1 position', ha='left', c=INK, size=FS)
    yy = rows[2]
    ax.plot(lx2 + 1.7, yy, marker='o', color=HALO, ms=5.6, mew=0, ls='none')
    ax.plot(lx2 + 1.7, yy, marker='o', color=INK2, ms=2.0, mew=0, ls='none')
    T(ax, lx2 + 4.8, yy, 'misclassified', ha='left', c=INK, size=FS)
    yy = rows[3]
    T(ax, lx2 + 1.7, yy - 0.1, '?', c=INK, size=FS + 0.6, w='normal')
    T(ax, lx2 + 4.8, yy, 'unlabelled sample', ha='left', c=INK, size=FS)


    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ('pdf',):
        path = os.path.join(OUT_DIR, f'figure_1.{ext}')
        fig.savefig(path, dpi=DPI, facecolor='white')
        print('saved', os.path.normpath(path))
    plt.close(fig)


if __name__ == '__main__':
    main()
