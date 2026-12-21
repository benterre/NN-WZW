"""Publication figure from frozen physical, continuum and no-refit results."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
SOURCES = {
    'grade': BASE/'audit/PHYSICAL_GRADE_CONVERGENCE.json',
    'continuum': BASE/'continuum/GRADE3_RESULTS.json',
    'grade4': BASE/'continuum/GRADE4_RESULTS.json',
    'learning': BASE/'learning/NO_REFIT_RESULTS.json',
}
DATA = {key: json.loads(path.read_text()) for key, path in SOURCES.items()}
BLUE, ORANGE = '#0072B2', '#D55E00'
COLORS = {'su2_3': BLUE, 'su3_2': ORANGE}
LABELS = {'su2_3': r'$\mathrm{SU}(2)_3$',
          'su3_2': r'$\mathrm{SU}(3)_2$'}


def main():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.titlesize': 12, 'axes.titleweight': 'semibold',
        'axes.labelsize': 10.5, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.fontsize': 8.5, 'axes.spines.top': False,
        'axes.spines.right': False, 'svg.fonttype': 'none',
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7),
                             gridspec_kw={'width_ratios': [1, 1.35, 1.2]})
    fig.subplots_adjust(left=.055, right=.985, bottom=.2, top=.84, wspace=.30)
    pct = FuncFormatter(lambda x, _: f'{x:g}%')

    # A: physical CAR grade convergence, with the independent 301-node KZ
    # comparison.  This panel does not use a finite-neural substitution.
    ax = axes[0]
    for side in COLORS:
        rows = [r for r in DATA['grade']['rows']
                if r['side'] == side and r['grade'] in [2, 3, 4]]
        rows.sort(key=lambda r: r['grade'])
        ys = [100*r['normalized_physical_CAR_vs_independent_KZ_RRMS'] for r in rows]
        ax.plot([r['grade'] for r in rows], ys, 'o-', color=COLORS[side],
                lw=1.9, markersize=6, label=LABELS[side])
        ax.annotate(f'{ys[-1]:.3f}%', (4, ys[-1]), xytext=(-6, -15),
                    textcoords='offset points', ha='right', fontsize=9,
                    color=COLORS[side])
    ax.set(title='Physical grade convergence', xlabel='Maximum grade $D$',
           ylabel='CAR response vs full KZ · RRMS',
           yscale='log', ylim=(.035, 1.12), xticks=[2, 3, 4])
    ax.set_yticks([.05, .1, .2, .5, 1.])
    ax.yaxis.set_major_formatter(pct)
    ax.minorticks_off()
    ax.grid(axis='y', color='#DDDDDD', linewidth=.6)
    ax.legend(frameon=False, loc='upper right')
    ax.text(.04, .04, 'CAR limit · 301 geometry nodes', transform=ax.transAxes,
            fontsize=8.5, color='#555555')

    # B: all 20 predeclared cells per side, without selecting a favorable
    # width/regulator path or dropping any finite-width failures.
    ax = axes[1]
    specs = [
        (131072, 'o', ':', .95, r'$L=2^{17}$'),
        (2097152, 's', '-', 1.8, r'$L=2^{21}$'),
        (33554432, '^', '--', 1.0, r'$L=2^{25}$'),
        ('joint', 'd', '-.', .9, r'$L=\lceil1000/\epsilon^2\rceil$'),
    ]
    epsilons = DATA['continuum']['protocol']['epsilon_ladder']
    for side in COLORS:
        for width, marker, style, lw, label in specs:
            rows = []
            for eps in epsilons:
                L = int(np.ceil(1000/eps**2)) if width == 'joint' else width
                candidates = [r for r in DATA['continuum']['rows']
                              if r['side'] == side and r['epsilon'] == eps and r['L'] == L]
                assert len(candidates) == 1
                rows.append(candidates[0])
            ax.plot(epsilons, [100*r['total_RRMS'] for r in rows],
                    color=COLORS[side], marker=marker, linestyle=style,
                    lw=lw, markersize=4.3, markerfacecolor='white',
                    markeredgewidth=.9)
    for side in COLORS:
        row = next(r for r in DATA['continuum']['rows']
                   if r['side'] == side and r['epsilon'] == .001 and r['L'] == 2097152)
        ax.scatter([.001], [100*row['total_RRMS']], s=85,
                   facecolors='none', edgecolors='#333333', linewidths=.9, zorder=6)
    ax.axhline(1., color='#777777', lw=.8, linestyle=(0, (4, 3)), zorder=0)
    ax.set(title='Actual neural regulator and width study',
           xlabel=r'Regulator $\epsilon$ (decreasing to the right)',
           ylabel='Finite-neural response vs full KZ · RRMS',
           xscale='log', yscale='log', ylim=(.09, 4), xlim=(.027, .0004))
    ax.set_xticks([.02, .005, .002, .001, .0005])
    ax.set_xticklabels(['.02', '.005', '.002', '.001', '.0005'])
    ax.set_yticks([.1, .2, .5, 1., 2.])
    ax.yaxis.set_major_formatter(pct)
    ax.minorticks_off()
    ax.grid(axis='y', color='#DDDDDD', linewidth=.6)
    handles = [Line2D([], [], color='#444444', marker=m, linestyle=s,
                      lw=lw, markersize=4, markerfacecolor='white', label=label)
               for _, m, s, lw, label in specs]
    ax.legend(handles=handles, frameon=False, loc='upper right',
              ncol=2, handlelength=2, columnspacing=.8)
    ax.text(.03, .045, 'Grade 3 · all 20 cells per theory',
            transform=ax.transAxes, fontsize=8.5, color='#555555')
    ax.text(.03, .11, 'Blue: SU(2)₃   Orange: SU(3)₂',
            transform=ax.transAxes, fontsize=8.5, color='#555555')

    # C: exact primary no-refit evaluation.  Each dot is a family RRMS;
    # the horizontal segments are arithmetic means of the five families.
    ax = axes[2]
    primary = DATA['learning']['protocol']['primary_target']
    rows = [r for r in DATA['learning']['rows'] if r['case'] == primary]
    assert len(rows) == 10
    legend = [Line2D([], [], color='#444444', marker='o', linestyle='None',
                     markerfacecolor='#444444', markersize=5, label='vs native target'),
              Line2D([], [], color='#444444', marker='s', linestyle='None',
                     markerfacecolor='white', markersize=5, label='vs full KZ'),
              Line2D([], [], color='#444444', lw=2, label='5-family mean')]
    for i, (direction, target) in enumerate([('A_to_B', 'su3_2'),
                                            ('B_to_A', 'su2_3')]):
        selected = sorted((r for r in rows if r['direction'] == direction),
                          key=lambda r: r['family'])
        for offset, metric, marker, face in [
                (-.18, 'native_RRMS', 'o', COLORS[target]),
                (.18, 'prediction_KZ_RRMS', 's', 'white')]:
            ys = [100*r[metric] for r in selected]
            jitters = np.linspace(-.055, .055, len(ys))
            ax.scatter(i+offset+jitters, ys, s=34, marker=marker,
                       facecolors=face, edgecolors=COLORS[target],
                       linewidths=1, zorder=4)
            mean = float(np.mean(ys))
            ax.plot([i+offset-.10, i+offset+.10], [mean, mean],
                    color=COLORS[target], lw=2.4, zorder=5)
    ax.axhline(1., color='#777777', lw=.8, linestyle=(0, (4, 3)), zorder=0)
    ax.text(-.43, 1.015, '1% family gate', fontsize=8, ha='left', color='#666666')
    ax.set(title='Frozen learner transfers without refitting',
           ylabel='Prepared-target prediction · family RRMS',
           xlim=(-.48, 1.48), ylim=(0., 1.12), xticks=[0, 1])
    ax.set_xticklabels([r'$\mathrm{SU}(2)_3\rightarrow\mathrm{SU}(3)_2$',
                        r'$\mathrm{SU}(3)_2\rightarrow\mathrm{SU}(2)_3$'])
    ax.set_yticks([0, .2, .4, .6, .8, 1.])
    ax.yaxis.set_major_formatter(pct)
    ax.grid(axis='y', color='#DDDDDD', linewidth=.6)
    ax.legend(handles=legend, frameon=False, loc='upper right')
    ax.text(.03, .68, '0 new fits · 0 target preparation labels',
            transform=ax.transAxes, fontsize=8.5, color='#555555')

    for label, ax in zip(['a', 'b', 'c'], axes):
        ax.text(-.11, 1.09, label, transform=ax.transAxes,
                fontsize=15, fontweight='bold')
    fig.text(.055, .065,
             'Actual charged probes under the original Fourier–Berezin law; '
             'frequency expectations retain every finite-width collision term.',
             fontsize=10, color='#444444')
    for ext in ['png', 'svg']:
        fig.savefig(ROOT/f'original_law_precision_and_transfer.{ext}',
                    dpi=300, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)

    caption = '''Actual charged neural probes: physical convergence and source-only transfer.
(a) Physical CAR finite-grade responses against an independently integrated full
KZ reference on 301 points in x∈[0.1,0.4], with fixed CAR normalization at x0=0.2.
Increasing grade from 2 to 4 reduces aggregate relative Frobenius errors from
0.4951% to 0.0564% in SU(2)₃ and from 0.7405% to 0.0910% in SU(3)₂. This
panel concerns the CAR limit, separately from the finite-neural calculations.
(b) All 20 prospectively frozen grade-3 regulator/width cells per theory, using
the actual neural angular features and exact finite-width frequency averaging.
Blue and orange identify SU(2)₃ and SU(3)₂ throughout panels (a,b); line/marker
styles identify width. The circles around square markers identify the frozen
practical cell ε=.001,L=2²¹. Its physical aggregate errors are 0.2174%/0.3186%,
and maximum sampled-node errors are 0.5286%/0.7746%, on the unchanged 34-node
grid. Regulator cutoffs are p₋=ε²,p₊=(log32−3logε)/ε. The path with
L=ceil(1000/ε²) reaches nominal widths as large as 4 billion; these are exact
expectations evaluated analytically, not sampled-bank cost demonstrations.
Every frozen cell, including those exceeding 1%, remains in the plot.
(c) Ten previously frozen source-trained preparations are replayed against
the new primary grade-3 target cell without any additional fits. Dots show
per-family RRMS across the Cartesian test of 201 preparation controls and
29 strictly unseen geometry points. Filled circles compare predictions to
the actual finite-neural ensemble target; open squares compare to full KZ.
Horizontal segments are arithmetic means of five family RRMS values per
direction, not confidence intervals. Colors identify the target theory.
All ten family RRMS values pass both 1% gates, but this is not a pointwise
prepared-vector guarantee: the largest native relative error of an
individual prepared vector is 4.139%. The original source cost is 48 real
fitting plus 16 real validation observations per family; unknown target
preparation observations and additional fitting counts are both zero.
The supplied physical basis operators and paired preparation map remain
public inputs. No superiority over target training is claimed. Radial
quadrature is validated by refinement; no outward-rounded interval
certificate, continuous-domain supremum, or typical-bank guarantee is asserted.

Supplementary same-law grade check (not mixed with the 301-node panel): at
ε=.001,L=2²¹ and the same 34-node domain, exact finite-neural grade-2→3→4
aggregate errors are 0.5456%→0.2174%→0.1176% for SU(2)₃ and
0.8077%→0.3186%→0.1526% for SU(3)₂. Grade-4 maximum-node errors are
0.2344%/0.3360%. This comparison uses separately fixed CAR normalizers,
unchanged frequency law and the actual physical determinant polynomials.
'''
    (ROOT/'caption.txt').write_text(caption)
    provenance = {
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in SOURCES.values()},
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'panel_a': 'Grade 2,3,4 only; actual CAR coefficients; all 301 geometry nodes',
        'panel_b': 'All 20 frozen cells per side, no exclusions or fitted trend',
        'panel_c': 'All ten primary families, deterministic display jitter, arithmetic means, no CI',
        'additional_fits': DATA['learning']['new_training_fits'],
        'axes': {'a': 'log relative error', 'b': 'log epsilon and relative error',
                 'c': 'linear relative error with zero baseline'},
        'artifacts': ['original_law_precision_and_transfer.png',
                      'original_law_precision_and_transfer.svg', 'caption.txt'],
    }
    (ROOT/'PLOT_PROVENANCE.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
