"""Figure 9 - component ablation of the bank (held-out test, 27 paired clusters, MZ detector).

One component is removed at a time; each panel shows the change against the full model with 95%
bootstrap intervals. The side of zero on which removing the component hurts is shaded.
(a) closed-set accuracy, operator and drift modes (router change off scale)
(b) recall of the unseen fault
(c) false adaptation rate WAR (share of unseen-fault windows accepted as a known class)
Values: component ablation.

Run:  python figure_9.py
Out:  ../rendered/figure_9.pdf
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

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

S, M, L = 8.6, 9.4, 10.2
plt.rcParams.update({'font.family': FAMILY, 'mathtext.fontset': 'stixsans', 'font.size': M,
                     'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'xtick.labelsize': S,
                     'ytick.labelsize': S, 'xtick.major.width': 0.6, 'ytick.major.size': 0,
                     'xtick.major.size': 2.5})
DPI = 600
INK, INK2, GRAY, LG = '#1b1b1a', '#4d4c49', '#a5a49e', '#e4e3de'
OPC = '#2a78d6'                      # operator mode (blue, proposed)
DRC = '#6250d6'                      # drift mode (purple, as the new condition in Figures 3, 6, 7)
OSC = '#334155'                      # open-set path
HURT = '#f4c4c4'                     # light red of Figure 1: worse without the component
PANEL = '#fbfbfa'

# ---------------------------------------------------------------- data (pp): value, low, high
ROWS = [('Likelihood router', '→ uniform average'),
        ('Pooled covariance', '→ one per module'),
        ('Typical-window queries', '→ random window'),
        ('Robust radius', '→ 99th percentile')]
ACC_OP = [(-20.36, -22.4, -18.2), (-1.09, -1.5, -0.7), (-1.04, -1.3, -0.8), (-0.04, -0.1, 0.0)]
ACC_DR = [(-20.00, -22.5, -17.4), (-1.08, -1.5, -0.7), (-0.94, -1.2, -0.7), (-0.02, -0.1, 0.0)]
RECALL = [(-10.58, -14.0, -7.3), (-2.20, -5.7, 1.1), (0.02, -3.7, 3.8), (1.77, -0.5, 4.2)]
WAR = [(-0.80, -2.3, 0.4), (-0.19, -3.5, 2.9), (-1.68, -4.3, 1.0), (33.38, 22.9, 43.8)]


def clear(v):
    """95% interval excludes zero (zero on the boundary counts as not clear)."""
    return v[1] > 0 or v[2] < 0


def point(a, v, y, c, xmin):
    if v[0] < xmin:                                       # off scale: arrow at the edge
        a.annotate('', xy=(xmin + 0.02, y), xytext=(xmin + 0.42, y),
                   arrowprops=dict(arrowstyle='-|>', color=c, lw=1.0, mutation_scale=7), zorder=5)
        a.text(xmin + 0.5, y, f'{v[0]:.1f}'.replace('-', '−'), fontsize=8.0, color=c, ha='left', va='center',
                fontweight='normal')
        return
    a.plot([v[1], v[2]], [y, y], color=c, lw=1.6, solid_capstyle='butt', zorder=3)
    filled = clear(v)
    a.plot(v[0], y, 'o', ms=4.6, mfc=c if filled else 'white', mec=c, mew=1.0, zorder=4)


def frame(a, xlim, hurt_left, title, xlabel):
    a.set_facecolor(PANEL)
    a.set_xlim(*xlim); a.set_ylim(3.6, -0.75)
    lo, hi = (xlim[0], 0) if hurt_left else (0, xlim[1])
    a.axvspan(lo, hi, color=HURT, alpha=0.35, lw=0, zorder=0)
    a.axvline(0, color=INK, lw=0.8, zorder=2)
    ytxt = -0.5
    if hurt_left:
        a.text(xlim[0] + 0.02 * (xlim[1] - xlim[0]), ytxt, '\u2190 worse without it', fontsize=8.0,
               color=INK, ha='left', va='center')
    else:
        a.text(xlim[1] - 0.02 * (xlim[1] - xlim[0]), ytxt, 'worse without it \u2192', fontsize=8.0,
               color=INK, ha='right', va='center')
    a.set_title(title, fontsize=L, fontweight='normal', loc='left', pad=4)
    a.set_xlabel(xlabel, fontsize=S, labelpad=2)
    for s in ('top', 'right', 'left'):
        a.spines[s].set_visible(False)
    a.spines['bottom'].set_color(INK2)
    for y in (0.5, 1.5, 2.5):
        a.axhline(y, color=LG, lw=0.6, zorder=1)


def main():
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 3.5), sharey=True,
                            gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.0]))
    fig.subplots_adjust(left=0.205, right=0.99, bottom=0.15, top=0.78, wspace=0.07)
    a, b, c = axs
    frame(a, (-3.2, 0.6), True, '(a) Closed-set accuracy', 'change in $A_{\\mathrm{last}}$ (pp)')
    frame(b, (-16.0, 7.0), True, '(b) Unseen-fault recall', 'change in recall (pp)')
    frame(c, (-8.0, 47.0), False, '(c) False adaptation', 'change in WAR (pp)')
    for i in range(4):
        point(a, ACC_OP[i], i - 0.16, OPC, -3.2)
        point(a, ACC_DR[i], i + 0.16, DRC, -3.2)
        point(b, RECALL[i], i, OSC, -16.0)
        point(c, WAR[i], i, OSC, -8.0)
    a.set_yticks(range(4))
    a.set_yticklabels([f'{n}\n' for n, _ in ROWS], fontsize=S, fontweight='normal', color=INK)
    for i, (_, r) in enumerate(ROWS):
        a.text(-0.035, i + 0.2, r, transform=a.get_yaxis_transform(), fontsize=8.0, color=INK,
               ha='right', va='center')
    h = [Line2D([], [], color=OPC, lw=1.6, marker='o', ms=4.6, mec=OPC, label='operator mode'),
         Line2D([], [], color=DRC, lw=1.6, marker='o', ms=4.6, mec=DRC, label='drift mode'),
         Line2D([], [], color=OSC, lw=1.6, marker='o', ms=4.6, mec=OSC, label='open-set path'),
         Line2D([], [], color=INK2, lw=1.6, marker='o', ms=4.6, mfc='white', mec=INK2,
                label='hollow: interval includes 0 (no clear effect)')]
    fig.legend(handles=h, loc='upper center', ncol=4, frameon=False, fontsize=8.2, handlelength=2.0,
               columnspacing=1.6, bbox_to_anchor=(0.56, 1.0))
    fig.text(0.56, 0.885, 'Each row removes one component;  dot = mean change, '
             'bar = 95% bootstrap interval;  shaded = it helps', fontsize=8.2,
             color=INK, ha='center', va='center')
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'figure_9.pdf')
    fig.savefig(out, dpi=DPI, facecolor='white')
    print('saved', os.path.abspath(out))


if __name__ == '__main__':
    main()
