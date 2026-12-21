"""Figure 10 - held-out results of the detector study (standalone).

(a) closed-set accuracy of each tuned detector relative to CC, three encoders, 95% intervals
(b) share of condition changes detected against false alarms per run (base encoder)
(c) effect of the martingale parameter epsilon on detection and accuracy (base encoder)
Values: detector table and CC ablation table of the paper; small / tiny encoder values from the
original detector-study runs (they match the ranges quoted in the text).

Run:  python figure_10.py
Out:  ../rendered/figure_10.pdf
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.gridspec import GridSpec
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
                     'ytick.labelsize': S, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
DPI = 600
INK, INK2, GRAY, LG = '#1b1b1a', '#4d4c49', '#a5a49e', '#e4e3de'
CCC = '#2a78d6'                      # CC, proposed (blue)
ENC = {'base': '#2a78d6', 'small': '#0e7490', 'tiny': '#a16207'}   # blue, teal, amber (Figure 2)
OFF = {'base': -0.22, 'small': 0.0, 'tiny': 0.22}
ZC = '#334155'
HURT = '#f4c4c4'                     # worse side, as in Figure 10
GOOD = '#d4f1e5'                     # better corner (green fill of Figure 1)
PANEL = '#fbfbfa'

# ---------------------------------------------------------------- data
NAMES = ['Page\u2013Hinkley', 'KS window', 'ADWIN-style', 'Tabular CUSUM', 'Median score (MZ)']
D = {'base': [(-2.70, -3.5, -2.1), (-0.82, -1.1, -0.6), (-0.45, -0.7, -0.2), (-0.40, -0.8, -0.1), (-1.25, -1.7, -0.9)],
     'small': [(-3.16, -3.8, -2.5), (-1.43, -1.9, -1.0), (-0.50, -0.7, -0.3), (-0.42, -0.7, -0.2), (-1.47, -1.9, -1.1)],
     'tiny': [(-2.63, -3.3, -2.0), (-0.61, -1.1, -0.1), (0.12, -0.3, 0.7), (-0.01, -0.5, 0.5), (-1.34, -1.9, -0.8)]}
# detected (%), false alarms per run (commissioning + recurrence), base encoder
PTS = {'PH': (86, 5.12 + 4.42), 'KS': (88, 0.13 + 0.21), 'ADWIN': (80, 0.00), 'CUSUM': (97, 0.28), 'CC': (99, 0.02)}
EPS = [0.2, 0.3, 0.5, 0.7, 0.9]
DA = [-0.07, -0.17, 0.0, -0.67, -3.31]
DET = [88, 94, 99, 99, 97]


def style(a):
    a.set_facecolor(PANEL)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        a.spines[s].set_color(INK2)


def accuracy(a):
    style(a)
    n = len(NAMES)
    a.axvspan(-4.2, 0, color=HURT, alpha=0.35, lw=0, zorder=0)
    a.axvline(0, color=CCC, lw=1.0, zorder=2)
    for e, rows in D.items():
        for i, (m, lo, hi) in enumerate(rows):
            y = i + OFF[e]
            a.plot([lo, hi], [y, y], color=ENC[e], lw=1.4, solid_capstyle='butt', zorder=3)
            clear = hi < 0 or lo > 0
            a.plot(m, y, 'o', ms=4.0, mfc=ENC[e] if clear else 'white', mec=ENC[e], mew=0.9, zorder=4)
    for y in [i + 0.5 for i in range(n - 1)]:
        a.axhline(y, color=LG, lw=0.6, zorder=1)
    a.set_yticks(range(n)); a.set_yticklabels(NAMES)
    a.tick_params(axis='y', length=0)
    a.set_ylim(n - 0.45, -1.0); a.set_xlim(-4.2, 1.2); a.set_xticks([-4, -3, -2, -1, 0, 1])
    a.text(-4.1, -0.68, '\u2190 worse than CC', fontsize=8.0, color=INK, ha='left', va='center')
    a.text(0.08, -0.68, 'CC', fontsize=8.0, color=CCC, ha='left', va='center', fontweight='normal')
    a.set_xlabel('$A_{\\mathrm{last}}$ relative to CC (pp)', fontsize=S, labelpad=2)
    a.set_title('(a) Accuracy of tuned detectors', fontsize=L, fontweight='normal', loc='left', pad=4)


def detection(a):
    style(a)
    a.add_patch(plt.Rectangle((-0.6, 95), 3.0, 6.0, fc=GOOD, ec='none', alpha=0.8, zorder=0))
    a.annotate('ideal corner:\nevery change found,\nno false alarm', xy=(2.3, 95.4), xytext=(3.0, 91.6),
               fontsize=7.8, color='#13795a', ha='left', va='center',
               arrowprops=dict(arrowstyle='-|>', color='#13795a', lw=0.6, mutation_scale=5, shrinkA=1, shrinkB=0))
    lab = {'PH': (-0.3, 1.6, 'right'), 'KS': (0.5, 0.0, 'left'), 'ADWIN': (0.5, 0.0, 'left'),
           'CUSUM': (0.5, -0.9, 'left')}
    for k, (det, fa) in PTS.items():
        if k == 'CC':
            a.plot(fa, det, marker='*', ms=10, mfc=CCC, mec='white', mew=0.5, zorder=5)
            a.text(fa + 0.55, det + 0.9, 'CC (not tuned)', fontsize=8.2, color=CCC, ha='left', va='center',
                   fontweight='normal')
        else:
            a.plot(fa, det, 'o', ms=4.8, mfc=GRAY, mec='white', mew=0.5, zorder=4)
            dx, dy, ha = lab[k]
            a.text(fa + dx, det + dy, k, fontsize=8.2, color=INK, ha=ha, va='center')
    a.set_xlim(-0.6, 10.4); a.set_ylim(77, 101)
    a.set_xticks([0, 2, 4, 6, 8, 10]); a.set_yticks([80, 85, 90, 95, 100])
    a.grid(color=LG, lw=0.6); a.set_axisbelow(True)
    a.set_xlabel('false alarms per run', fontsize=S, labelpad=2)
    a.set_ylabel('changes detected (%)', fontsize=S, labelpad=2)
    a.set_title('(b) Detection vs false alarms', fontsize=L, fontweight='normal', loc='left', pad=4)


def epsilon(at, ab):
    for a in (at, ab):
        style(a)
        a.axvline(0.5, color=CCC, lw=0.8, ls=(0, (1.5, 1.2)), zorder=1)
        a.set_xlim(0.12, 0.98); a.set_xticks([0.2, 0.5, 0.7, 0.9]); a.set_xticks([0.3], minor=True)
        a.grid(axis='y', color=LG, lw=0.6); a.set_axisbelow(True)
    at.plot(EPS, DET, color=ZC, lw=1.2, marker='o', ms=4.0, mec='white', mew=0.5, zorder=3)
    at.plot(0.5, 99, 'o', ms=5.0, mfc=CCC, mec='white', mew=0.5, zorder=4)
    at.set_ylim(84, 102); at.set_yticks([85, 90, 95, 100])
    at.set_ylabel('detected (%)', fontsize=S, labelpad=2)
    at.tick_params(labelbottom=False)
    at.text(0.52, 86.0, 'default $\\epsilon=\\frac{1}{2}$', fontsize=8.0, color=CCC, ha='left', va='center')
    ab.axhspan(-3.8, 0, color=HURT, alpha=0.35, lw=0, zorder=0)
    ab.axhline(0, color=INK2, lw=0.6, zorder=1)
    ab.plot(EPS, DA, color=ZC, lw=1.2, marker='o', ms=4.0, mec='white', mew=0.5, zorder=3)
    ab.plot(0.5, 0.0, 'o', ms=5.0, mfc=CCC, mec='white', mew=0.5, zorder=4)
    ab.set_ylim(-3.8, 0.6); ab.set_yticks([-3, -2, -1, 0])
    ab.set_ylabel('$\\Delta A_{\\mathrm{last}}$ (pp)', fontsize=S, labelpad=2)
    ab.set_xlabel('martingale parameter $\\epsilon$', fontsize=S, labelpad=2)
    ab.text(0.16, -3.25, 'worse than default', fontsize=7.8, color=INK, ha='left', va='center')
    at.set_title('(c) Effect of $\\epsilon$', fontsize=L, fontweight='normal', loc='left', pad=4)


def main():
    fig = plt.figure(figsize=(7.16, 3.4))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.3, 1.0, 0.95], height_ratios=[1, 1],
                  left=0.165, right=0.99, bottom=0.15, top=0.80, wspace=0.42, hspace=0.12)
    accuracy(fig.add_subplot(gs[:, 0]))
    detection(fig.add_subplot(gs[:, 1]))
    epsilon(fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2]))
    h = [Line2D([], [], color=ENC[e], lw=1.4, marker='o', ms=4.0, mec=ENC[e], label=f'FreqFault-{e}')
         for e in ENC]
    h.append(Line2D([], [], color=INK2, lw=1.4, marker='o', ms=4.0, mfc='white', mec=INK2,
                    label='hollow: interval includes 0'))
    fig.legend(handles=h, loc='upper center', ncol=4, frameon=False, fontsize=8.2, handlelength=2.0,
               columnspacing=1.6, bbox_to_anchor=(0.56, 1.0))
    fig.text(0.56, 0.885, 'All detectors run in the same bank; classical ones tuned, '
             'CC at nominal $A=10^4$.  (b), (c): base encoder', fontsize=8.2,
             color=INK, ha='center', va='center')
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'figure_10.pdf')
    fig.savefig(out, dpi=DPI, facecolor='white')
    print('saved', os.path.abspath(out))


if __name__ == '__main__':
    main()
