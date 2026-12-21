"""Frozen physical-origin averaging test for Gaussian FEM metric stress.

This diagnoses mesh-origin dependence using action-derived covariances.  A
held-out mesh is evaluated after the prescribed exploratory resolutions; no
central-charge benchmark or coefficient target enters the protocol.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from direct_wzw_planar_control import (_write_json, default_protocol, dirichlet_covariance,
                                       pole_fit, probe_pairs, protocol_hash)
from direct_wzw_metric_control import global_face_derivatives, probe_face_weights
from direct_wzw_surfaces import plane_patch


def origin_protocol() -> dict:
    protocol=default_protocol()
    centres=np.linspace(-.25,.25,5)
    protocol.update(schema=4,cases=[[24,8.],[36,8.],[48,8.],[32,8.]],
                    held_out_mesh=32,separations=[1.5],
                    centres=[[float(x),float(y)] for y in centres for x in centres],
                    origin_average='25 equally weighted fixed physical centres on5x5grid in[-.25,.25]^2',
                    stress='Exact FE metric source: square face derivative then smear composite',
                    fit='Equal-weight complex fit on all prescribed origins and angles at common r=1.5',
                    rationale='Test whether changing phase of sparse probes relative to mesh caused cutoff oscillation; never target a coefficient value',
                    sample_count_per_seed=0,sample_seeds=[],
                    negative_controls=[],benchmark_values_used_in_estimation=False)
    return protocol


def run(source: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('use a new output directory')
    output.mkdir(parents=True,exist_ok=True)
    protocol=origin_protocol()
    source_protocol=json.loads((source/'protocol.json').read_text(encoding='utf-8'))['protocol']
    for key in ('level','coordinate_networks'):
        if source_protocol[key]!=protocol[key]:
            raise ValueError(f'covariance source protocol mismatch: {key}')
    _write_json(output/'protocol.json',{'protocol':protocol,'sha256':protocol_hash(protocol)})
    points,z,groups,centres=probe_pairs(protocol)
    results=[]
    for n,length in protocol['cases']:
        surface=plane_patch(n,length)
        path=source/f'n{n}_L{length:g}.npz'
        if path.exists():
            with np.load(path) as prior:
                covariance=prior['coefficient_covariance']
            source_label=str(path)
        else:
            _,_,covariance=dirichlet_covariance(surface,protocol['level'])
            source_label='new inverse of action-derived Dirichlet stiffness'
        weights_full=probe_face_weights(surface,points)
        selected=np.flatnonzero(np.any(weights_full!=0,axis=0))
        weights=weights_full[:,selected]
        derivative=global_face_derivatives(surface,selected)
        face_covariance=derivative@covariance@derivative.T
        factor=2*protocol['level']**2*protocol['coordinate_networks']
        current_covariance=weights@face_covariance@weights.T
        stress_covariance=factor*weights@(face_covariance**2)@weights.T
        index=np.arange(len(z))
        tt=stress_covariance[2*index,2*index+1]
        current=current_covariance[2*index,2*index+1]
        local=2*z**4*tt
        angle_means=np.array([local[groups[:,1]==ia].mean() for ia in range(4)])
        angular=float(np.max(np.abs(angle_means-angle_means.mean()))/max(abs(angle_means.mean()),1e-300))
        h=length/n
        boundary=np.minimum(length/2-abs(points[::2]),length/2-abs(points[1::2])).min(axis=1)
        eligible=(abs(z)/h>=protocol['checks']['minimum_separation_over_h']) & (boundary/abs(z)>=protocol['checks']['minimum_boundary_distance_over_separation'])
        if not eligible.all():
            raise ArithmeticError('frozen common physical probes fail geometric eligibility')
        outpath=output/f'n{n}_L{length:g}.npz'
        np.savez_compressed(outpath,points=points,z=z,groups=groups,centres=centres,
                            selected_faces=selected,face_weights=weights,face_derivative=derivative,
                            coefficient_covariance=covariance,connected_tt=tt,pair_current=current,
                            local_coefficients=local,eligible=eligible,angle_means=angle_means)
        fit=pole_fit(z,tt)
        # Raw per-origin residual detects translation variation as well as
        # angular shape. The final observable is the predeclared origin mean.
        grouped_tt=np.array([tt[groups[:,1]==ia].mean() for ia in range(4)])
        grouped_z=np.array([z[groups[:,1]==ia][0] for ia in range(4)])
        fit_averaged=pole_fit(grouped_z,grouped_tt)
        result={'n':n,'length':length,'held_out':n==protocol['held_out_mesh'],
                'fit_all_raw_probes':fit,'fit_prescribed_origin_average':fit_averaged,
                'angle_coefficients':angle_means,'angular_relative_spread':angular,
                'origin_relative_spread_by_angle':[float(np.std(local[groups[:,1]==ia])/max(abs(angle_means[ia]),1e-300)) for ia in range(4)],
                'minimum_separation_over_h':float((abs(z)/h).min()),
                'minimum_boundary_distance_over_separation':float((boundary/abs(z)).min()),
                'covariance_source':source_label,'raw':str(outpath)}
        results.append(result)
        _write_json(output/'analytic_results.json',results)
        print(n,fit_averaged,'angular',angular,flush=True)
    changes=[]
    for i,first in enumerate(results):
        for second in results[i+1:]:
            a=first['fit_prescribed_origin_average']['coefficient']
            b=second['fit_prescribed_origin_average']['coefficient']
            changes.append({'first_n':first['n'],'second_n':second['n'],
                            'involves_held_out':first['held_out'] or second['held_out'],
                            'relative_change':float(abs(a-b)/abs(b))})
    checks=protocol['checks']
    summary={'protocol_sha256':protocol_hash(protocol),
             'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'scope':'Gaussian metric-stress origin-average diagnostic; not interacting WZW',
             'cases':results,'identical_physical_window_comparisons':changes,
             'all_shape_gates_pass':all(row['angular_relative_spread']<=checks['max_spin4_relative_spread'] and row['fit_prescribed_origin_average']['relative_residual']<=checks['max_pole_relative_residual'] for row in results),
             'all_refinement_gates_pass':all(row['relative_change']<=checks['max_same_volume_refinement_relative_change'] for row in changes),
             'known_c_benchmark_used':False,'continuum_central_charge_accepted':False}
    _write_json(output/'summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    for result in results:
        ax.plot(np.array(protocol['angles'])/np.pi,np.array(result['angle_coefficients']).real,'o-',label=f"n={result['n']}"+(' (held out)' if result['held_out'] else ''))
    ax.set(xlabel='angle / pi, r=1.5',ylabel='Re origin mean[2 z^4 TT connected]',title='Fixed physical origin averaging: true FEM metric stress')
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(output/'origin_average_control.png',dpi=170)
    fig.savefig(output/'origin_average_control.pdf')
    plt.close(fig)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.source,args.output)


if __name__=='__main__':
    main()
