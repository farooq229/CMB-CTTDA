"""Figure 8 - label efficiency (k = 5) of CMB-AL-Op-PC against TypiClust (standalone).

x: expert labels per run, y: final balanced accuracy A_last; q = expert queries per class per new
condition (q = 0 is source only). The diamond is the supervised per-condition model (Ref-LDA).
q = 2, the knee used in the paper, is ringed, and the label saving against Ref-LDA is marked.
Values: original label-efficiency runs.

Run:  python figure_8.py
Out:  ../rendered/figure_8.pdf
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
                     'ytick.labelsize': S, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
DPI = 600
INK, INK2, GRAY, LG = '#1b1b1a', '#4d4c49', '#a5a49e', '#e4e3de'
CMBC = '#2a78d6'                     # proposed (blue, as module M1 in Figures 1-7)
ZC = '#334155'
PANEL = '#fbfbfa'

# ---------------------------------------------------------------- data (labels per run, A_last %)
TY = {'PU': ([70, 112, 150, 186, 218], [66.79, 79.73, 93.82, 96.29, 97.14]),
      'MCC5': ([115, 184, 250, 315, 378], [45.12, 84.10, 91.66, 93.74, 94.05]),
      'MCC5-order': ([115, 184, 251, 314, 372], [40.74, 83.28, 93.00, 94.69, 95.10])}
CMB = {'PU': ([70, 112, 154, 192, 224], [66.79, 86.94, 97.24, 98.50, 98.72]),
       'MCC5': ([115, 184, 253, 322, 391], [45.12, 82.75, 93.29, 94.36, 94.94]),
       'MCC5-order': ([115, 184, 253, 322, 391], [40.74, 83.67, 94.67, 95.89, 96.24])}
REF = {'PU': (280, 98.83), 'MCC5': (460, 95.76), 'MCC5-order': (460, 96.64)}
XLIM = {'PU': (45, 305), 'MCC5': (90, 485), 'MCC5-order': (90, 485)}


def main():
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 3.3), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.165, top=0.80, wspace=0.08)
    for k, (a, ds) in enumerate(zip(axs, CMB)):
        a.set_facecolor(PANEL)
        x, y = CMB[ds]
        tx, ty = TY[ds]
        rl, ra = REF[ds]
        a.axhline(ra, color=ZC, lw=0.7, ls=(0, (3, 2)), zorder=1)
        a.plot(tx, ty, color=GRAY, lw=1.1, ls=(0, (3, 1.6)), marker='s', ms=3.6, mec='white', mew=0.4,
               zorder=3)
        a.plot(x, y, color=CMBC, lw=1.6, marker='o', ms=4.6, mec='white', mew=0.6, zorder=4)
        a.plot(rl, ra, marker='D', ms=5.0, color=ZC, mec='white', mew=0.5, ls='none', zorder=5)
        # q labels on the proposed curve
        for q in range(5):
            dx, dy, ha = (7, -1, 'left') if q == 0 else (0, 6, 'center')
            a.annotate(f'$q$={q}', (x[q], y[q]), textcoords='offset points', xytext=(dx, dy),
                       fontsize=7.8, color=CMBC, ha=ha, va='bottom' if q else 'center')
        # the knee: q = 2
        a.plot(x[2], y[2], marker='o', ms=9.5, mfc='none', mec=ZC, mew=0.8, zorder=6)
        # label saving against the fully labelled model
        yb = 53.0
        for xx, yy in [(x[2], y[2]), (rl, ra)]:
            a.plot([xx, xx], [yb, yy], color=GRAY, lw=0.5, ls=(0, (1.2, 1.2)), zorder=2)
        a.annotate('', xy=(x[2], yb), xytext=(rl, yb), zorder=5,
                   arrowprops=dict(arrowstyle='-|>', color=ZC, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=6))
        save = 100 * (1 - x[2] / rl)
        a.text((x[2] + rl) / 2, yb + 1.8, f'{save:.0f}% fewer labels,\n{ra - y[2]:.1f} pp below', fontsize=7.8,
               color=ZC, ha='center', va='bottom', linespacing=1.1)
        a.set_xlim(*XLIM[ds]); a.set_ylim(35, 104); a.set_yticks([40, 50, 60, 70, 80, 90, 100])
        a.grid(axis='y', color=LG, lw=0.6); a.set_axisbelow(True)
        a.set_title(ds, fontsize=L, fontweight='normal', pad=4)
        a.set_xlabel('expert labels per run', fontsize=S, labelpad=2)
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            a.spines[s].set_color(INK2)
        if k == 0:
            a.set_ylabel(r'final accuracy $A_{\mathrm{last}}$ (%)', fontsize=S, labelpad=2)
            a.annotate('knee: $q$ = 2\n(used in the paper)', (x[2], y[2]), textcoords='offset points',
                       xytext=(14, -26), fontsize=7.8, color=ZC, ha='left', va='center',
                       arrowprops=dict(arrowstyle='-', color=ZC, lw=0.5, shrinkA=0, shrinkB=4))
    h = [Line2D([], [], color=CMBC, lw=1.6, marker='o', ms=4.6, mec='white', label='CMB-AL-Op-PC (proposed)'),
         Line2D([], [], color=GRAY, lw=1.1, ls=(0, (3, 1.6)), marker='s', ms=3.6, mec='white', label='TypiClust'),
         Line2D([], [], color=ZC, lw=0.7, ls=(0, (3, 2)), marker='D', ms=5.0, mec='white',
                label='Ref-LDA (k labels per class per condition)')]
    fig.legend(handles=h, loc='upper center', ncol=3, frameon=False, fontsize=S, handlelength=2.6,
               columnspacing=2.0, bbox_to_anchor=(0.53, 1.0))
    fig.text(0.53, 0.885, '$k$ = 5 labelled windows per class at commissioning;  '
             '$q$ = expert queries per class per new condition ($q$ = 0: source only)',
             fontsize=8.2, color=INK, ha='center', va='center')
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, 'figure_8.pdf')
    fig.savefig(out, dpi=DPI, facecolor='white')
    print('saved', os.path.abspath(out))


if __name__ == '__main__':
    main()
