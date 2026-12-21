"""Second Gaussian-Poisson control: an independently integrated cubic toy.

The complex action is S=q.q/2+i*eta*x*y*z on R^3, with a normalized
Gaussian positive proposal. This is not an SU(2), Haar, or WZW ensemble.
It tests the full-score identity and actual complex-ratio variance before a
production implementation. No CFT observable or central charge is supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from direct_wzw_planar_control import _write_json, protocol_hash


def second_control_fields(q,eta,a=1+.2j,b=.7-.35j):
    """Ordinary symmetric A=a*I, B=b*I preserve the harmonic conditions.

    W=eta*x*y*z, P5=-3i*a*b*|q|^2*W, P3=-15i*a*b*W,
    Delta P5=-54i*a*b*W, and
    f1=i*a*b*W*(3*|q|^2+43)/5 solve L0 f1=P5+P3.
    Dot products are algebraic: none conjugate the complex coefficients.
    """
    q=np.asarray(q,dtype=float)
    if q.shape[-1:]!=(3,) or not np.isfinite(q).all() or not np.isfinite(eta):
        raise ValueError('finite real coordinates (...,3) and eta required')
    product=a*b
    radius2=np.sum(q*q,axis=-1)
    w=eta*np.prod(q,axis=-1)
    dw=eta*np.stack((q[...,1]*q[...,2],q[...,0]*q[...,2],q[...,0]*q[...,1]),axis=-1)
    p5=-3j*product*radius2*w
    p3=-15j*product*w
    lap_p5=-54j*product*w
    f1=1j*product*w*(3*radius2+43)/5
    gradient_f1=1j*product*(6*q*w[...,None]+(3*radius2+43)[...,None]*dw)/5
    observable=product*radius2**2
    e0=15*product
    first=e0+p5+p3
    score_delta=1j*dw
    correction=np.sum(score_delta*gradient_f1,axis=-1)
    second=first-(p5+p3)+correction
    return {'w':w,'gradient_w':dw,'p5':p5,'p3':p3,'laplacian_p5':lap_p5,
            'f1':f1,'gradient_f1':gradient_f1,'raw':observable,
            'first':first,'second':second,
            'omit_full_second_score':np.broadcast_to(e0,radius2.shape)}


def quadrature(order,eta,a=1+.2j,b=.7-.35j):
    x,weights=np.polynomial.hermite.hermgauss(order)
    x,weights=np.sqrt(2)*x,weights/np.sqrt(np.pi)
    q=np.stack(np.meshgrid(x,x,x,indexing='ij'),axis=-1).reshape(-1,3)
    probability=np.prod(np.stack(np.meshgrid(weights,weights,weights,indexing='ij'),axis=-1),axis=-1).ravel()
    values=second_control_fields(q,eta,a,b)
    phase=np.exp(-1j*values['w'])
    mean_phase=probability@phase
    means={key:probability@(phase*values[key])/mean_phase
           for key in ('raw','first','second','omit_full_second_score')}
    # Include the random phase denominator through the ratio influence
    # phi*(O-mu)/E(phi). Because |phi|=1, this reduces algebraically below.
    reference=means['raw']
    variances={key:float(probability@(np.abs(values[key]-reference)**2)/abs(mean_phase)**2)
               for key in ('raw','first','second')}
    return {'order':order,'eta':eta,'a':a,'b':b,'mean_phase':mean_phase,
            'means':means,'ratio_influence_variances':variances,
            'first_identity_error':float(abs(means['first']-reference)),
            'second_identity_error':float(abs(means['second']-reference)),
            'omitted_second_score_bias':float(abs(means['omit_full_second_score']-reference)),
            'first_to_second_variance_reduction':variances['first']/variances['second'],
            'raw_to_first_variance_reduction':variances['raw']/variances['first'],
            'raw_to_second_variance_reduction':variances['raw']/variances['second'],
            'q':q,'probability':probability,'phase':phase,
            'raw':values['raw'],'first':values['first'],'second':values['second']}


def default_protocol():
    return {'model':'3D Gaussian positive proposal; full action q.q/2+i*eta*x*y*z; not WZW',
            'etas':[.025,.075,.15,.3],
            'a':{'real':1.,'imag':.2},'b':{'real':.7,'imag':-.35},
            'quadrature_orders':[24,40,56],
            'observable':'(q.T A q)(q.T B q), A=aI3, B=bI3',
            'estimator1':'Gaussian Poisson control with full complex score',
            'estimator2':'subtract P=i gradW.gradf0, then add full delta_score.gradf1',
            'acceptance':{'mean_identity_absolute_error':1e-8,'last_refinement_absolute_change':1e-8},
            'variance_metric':'iid complex self-normalized-ratio influence variance, including phase denominator',
            'negative_control':'omit delta_score.gradf1 after subtracting P; this is biased',
            'harmonic_scope':'trilinear W across three channels; A/B have identical spatial blocks in each channel',
            'known_wzw_input':False}


def run(output):
    output=Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('use a new output directory to preserve evidence')
    output.mkdir(parents=True,exist_ok=True)
    protocol=default_protocol()
    _write_json(output/'protocol.json',{'protocol':protocol,'sha256':protocol_hash(protocol)})
    a=complex(**protocol['a'])
    b=complex(**protocol['b'])
    rows=[]
    for eta in protocol['etas']:
        sequence=[quadrature(order,eta,a,b) for order in protocol['quadrature_orders']]
        fine=sequence[-1]
        arrays={key:value for key,value in fine.items() if isinstance(value,np.ndarray)}
        path=output/f'eta{eta:g}.npz'
        np.savez_compressed(path,**arrays)
        row={key:value for key,value in fine.items() if not isinstance(value,np.ndarray)}
        row['refinement']=[{'order':value['order'],'means':value['means'],
                            'first_identity_error':value['first_identity_error'],
                            'second_identity_error':value['second_identity_error']}
                           for value in sequence]
        row['last_refinement_change']=max(abs(sequence[-1]['means'][key]-sequence[-2]['means'][key])
                                           for key in ('raw','first','second'))
        criteria=protocol['acceptance']
        row['identity_and_quadrature_pass']=(max(row['first_identity_error'],row['second_identity_error'])
                                            <criteria['mean_identity_absolute_error']
                                            and row['last_refinement_change']<criteria['last_refinement_absolute_change'])
        row['raw_file']=str(path)
        rows.append(row)
        _write_json(output/'results.json',rows)
        print('eta',eta,'identity error',row['second_identity_error'],
              'variance first/second',row['first_to_second_variance_reduction'],
              'converged',row['identity_and_quadrature_pass'],flush=True)
    summary={'scope':'exact second-control identity and measured variance in a cubic Gaussian toy, not WZW',
             'protocol_sha256':protocol_hash(protocol),
             'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cases':rows,
             'production_second_control_implemented':False}
    _write_json(output/'summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    for key in ('raw','first','second'):
        ax.plot(protocol['etas'],[row['ratio_influence_variances'][key] for row in rows],'o-',label=key)
    ax.set(xlabel='cubic coupling eta',ylabel='iid complex ratio influence variance',
           title='Cubic phase toy: full-score Gaussian-Poisson controls',yscale='log')
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(output/'second_control_variance.png',dpi=170)
    fig.savefig(output/'second_control_variance.pdf')
    plt.close(fig)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.output)


if __name__=='__main__':
    main()
