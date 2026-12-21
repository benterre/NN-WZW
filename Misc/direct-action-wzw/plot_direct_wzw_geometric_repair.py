"""Plot frozen pole-family action data; no field evaluation or new sampling."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import wzw_progress

from wzw_progress import progress_run


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(output, progress):
    root = Path(__file__).resolve().parent
    output = Path(output)
    if output.exists():
        raise FileExistsError('Preserve existing figure evidence')
    old = root / 'output/direct_wzw_followup/south_pole_quadrature_v2'
    geo = root / 'output/direct_wzw_followup/geometric_wz_validation_v1'
    old_summary = json.loads((old / 'summary.json').read_text())
    geo_summary = json.loads((geo / 'summary.json').read_text())
    for folder, summary in ((old, old_summary), (geo, geo_summary)):
        if digest(folder / 'protocol.json') != summary['protocol_sha256']:
            raise ValueError('Input protocol mismatch')
    if digest(geo / 'raw.npz') != geo_summary['raw_sha256']:
        raise ValueError('Geometric raw archive mismatch')
    if not old_summary['all_checks_pass'] or not geo_summary['all_converged']:
        raise ValueError('Input diagnostics have not passed')
    for filename in (old / 'family.npz', geo / 'raw.npz'):
        with np.load(filename, allow_pickle=False) as data:
            for key in data.files:
                if not np.isfinite(data[key]).all():
                    raise ValueError('Nonfinite raw array: ' + key)
    old_rows = [row for row in old_summary['rows'] if 1e-6 <= row['epsilon'] <= .03]
    geo_rows = [dict(epsilon=value['description']['epsilon'],
                     gamma=value['gamma'], kinetic=value['kinetic'])
                for key, value in geo_summary['results'].items()
                if key.startswith('pole_') and value['description']['epsilon'] >= 0]
    old_rows.sort(key=lambda row: row['epsilon'])
    geo_rows.sort(key=lambda row: row['epsilon'])
    selected = np.array([[r['epsilon'], r['gamma_capped'], r['kinetic']] for r in old_rows])
    geometric = np.array([[r['epsilon'], r['gamma'], r['kinetic']] for r in geo_rows])
    if not np.isfinite(selected).all() or not np.isfinite(geometric).all():
        raise ValueError('Nonfinite plotting data')
    output.mkdir(parents=True)
    (output / 'source').mkdir()
    for name in (Path(__file__).name, 'wzw_progress.py'):
        (output / 'source' / name).write_bytes((Path(wzw_progress.__file__) if name == 'wzw_progress.py' else root / name).read_bytes())
    inputs = (old / 'protocol.json', old / 'summary.json', old / 'family.npz',
              geo / 'protocol.json', geo / 'summary.json', geo / 'raw.npz')
    record = {
        'utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Frozen action values on a deterministic regular field family; no probability, continuum, or sampling-variance inference.',
        'input_sha256': {str(p.relative_to(root)): digest(p) for p in inputs},
        'source_sha256': {p.name: digest(p) for p in (output / 'source').iterdir()},
        'selected_old_rows': old_rows,
        'selected_geometric_rows': geo_rows,
        'gamma_plot_branch': 'Only epsilon>0. The epsilon=0 limit is explicitly annotated; no branch connection is drawn across zero.',
        'old_kinetic_limit_annotation': 'Smallest displayed epsilon=1e-6, not an independently evaluated epsilon=0 value.'
    }
    (output / 'data.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    with progress.task('Geometric repair figure', total=1, unit='figures') as task:
        with plt.rc_context({'font.size': 10, 'axes.spines.top': False,
                             'axes.spines.right': False, 'savefig.facecolor': 'white'}):
            fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), constrained_layout=True)
            axes[0].loglog(selected[:, 0], selected[:, 1], 'o-', color='#b3442d',
                           label='Fixed north-potential rule')
            positive = geometric[:, 0] > 0
            axes[0].loglog(geometric[positive, 0], geometric[positive, 1], 's-',
                           color='#176c8e', label='Geometric integral')
            axes[0].text(.045, .46, r'$\Gamma_{\rm geo}(0)=\pi$' + '\n' + r'$\Gamma_Q\sim\epsilon^{-2}$',
                         transform=axes[0].transAxes)
            axes[0].set(xlabel=r'South-pole displacement $\epsilon>0$',
                        ylabel=r'WZ representative $\Gamma$',
                        title='A regular field exposes the potential pole')
            axes[0].legend(loc='upper right', fontsize=8.5, frameon=False)
            axes[1].plot(selected[:, 0], selected[:, 2], 'o-', color='#b3442d',
                         label='Fixed kinetic rule')
            axes[1].plot(geometric[:, 0], geometric[:, 2], 's-', color='#176c8e',
                         label='Geometric kinetic integral')
            axes[1].annotate(r'$S_Q\to547.812$', xy=(0., selected[0, 2]),
                             xytext=(.003, 526), arrowprops={'arrowstyle': '-', 'color': '.4'})
            axes[1].annotate(r'$S_{\rm geo}(0)=467.438$', xy=(0., geometric[0, 2]),
                             xytext=(.003, 485), arrowprops={'arrowstyle': '-', 'color': '.4'})
            axes[1].set(xlabel=r'South-pole displacement $\epsilon\geq0$',
                        ylabel=r'Kinetic action ($k=32$)',
                        title='The kinetic quadrature also needs repair', ylim=(453, 562))
            axes[1].legend(loc='center right', fontsize=8.5, frameon=False)
            for ax in axes:
                ax.grid(alpha=.18)
            fig.savefig(output / 'geometric_action_repair.pdf')
            fig.savefig(output / 'geometric_action_repair.png', dpi=180)
            plt.close(fig)
        task.advance()
    return {'output': str(output), 'figure_sha256': {
        path.name: digest(path) for path in output.glob('geometric_action_repair.*')}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='output/direct_wzw_followup/geometric_action_figure_v1')
    args = parser.parse_args()
    with progress_run('Direct NN-WZW geometric action figure',
                      'Plot frozen deterministic action data') as progress:
        result = run(args.output, progress)
    print(json.dumps(result, indent=2))
