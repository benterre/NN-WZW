"""Exact target-inversion pairing of saved direct SU(2) NN observations.

The positive exp-Haar measure and metric stress are even under weights ->
-weights; the WZ functional is odd. Pairing keeps the signed cos(k*Gamma)
denominator and the complete phase-weighted numerator. This is not phase
quenching and does not double the independent sample count. Spatial complex
stress components and fitted coefficients are never forced to be real.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from direct_wzw_su2 import Config, SU2Plane, _tensor, quaternion_matrix
from direct_wzw_stein import MetricStein, complex_delta_score, fit_summary
from direct_wzw_statistics import reweight, autocorrelation_ess, split_rhat
from direct_wzw_su2_ward import jsonable


def paired_numerators(phase,positive,negative):
    """Average two weighted values; retain a signed real cosine denominator."""
    phase=np.asarray(phase)
    positive,negative=np.asarray(positive),np.asarray(negative)
    if positive.shape!=negative.shape or positive.shape[:phase.ndim]!=phase.shape:
        raise ValueError('observable sample axes must match phases')
    if not np.allclose(abs(phase),1.,rtol=1e-6,atol=1e-8):
        raise ValueError('unit WZ phases required')
    factor=phase.reshape(*phase.shape,*([1]*(positive.ndim-phase.ndim)))
    return .5*(factor*positive+factor.conj()*negative),phase.real.copy()


def connected_ratio(one_numerator,pair_numerator,denominator,block_size,minimum_snr=5.):
    """Joint ratio and connected subtraction for a real or complex denominator.

    Unit-weight reweighting obtains joint delete-block means of the already
    weighted numerators and denominator. The desired ratio is then formed
    inside EVERY replicate. Thus signed cosines are never passed off as unit
    phases or replaced by their absolute value.
    """
    one,pair,den=map(np.asarray,(one_numerator,pair_numerator,denominator))
    if den.ndim!=2 or pair.ndim!=3 or not pair.shape[-1] or pair.shape[:2]!=den.shape or one.shape!=(*den.shape,2*pair.shape[-1]):
        raise ValueError('matching chain/sample arrays with two one-point values per pair required')
    if not all(np.isfinite(value).all() for value in (one,pair,den)) or not np.isfinite(minimum_snr) or minimum_snr<=0:
        raise ValueError('finite input arrays and positive finite minimum_snr required')
    vector=np.concatenate((pair,one,den[...,None]),axis=-1)
    joint=reweight(vector,np.ones_like(den,dtype=complex),block_size,min_phase_snr=minimum_snr)
    mean,replicas=joint['estimate'],joint['jackknife_replicas']
    count=pair.shape[-1]
    den_mean,den_replicas=mean[-1],replicas[:,-1]
    packed=np.stack((den_replicas.real,den_replicas.imag),axis=-1)
    delta=packed-packed.mean(axis=0)
    den_cov=(len(packed)-1)/len(packed)*delta.T@delta
    den_error=float(np.sqrt(max(np.trace(den_cov),0)))
    den_snr=float(abs(den_mean)/den_error) if den_error>0 else (float('inf') if abs(den_mean)>0 else 0.)
    reasons=[] if joint['valid'] else ['nonfinite joint means or invalid block statistics']
    if not np.isfinite(den_cov).all() or not np.isfinite(den_mean) or not np.isfinite(den_replicas).all() or not np.isfinite(den_error) or np.isnan(den_snr):
        reasons.append('nonfinite denominator arithmetic')
    tolerance=np.finfo(float).eps*8*max(1.,float(np.max(abs(den_replicas))))
    if abs(den_mean)<=tolerance or np.any(abs(den_replicas)<=tolerance):
        reasons.append('unresolved signed or complex denominator')
    if den_snr<minimum_snr:
        reasons.append('denominator below required signal-to-noise')
    if reasons:
        estimate=np.full(count,np.nan+1j*np.nan)
        connected_replicas=np.full((len(replicas),count),np.nan+1j*np.nan)
        covariance=np.full((2*count,2*count),np.nan)
        pair_means=np.full(count,np.nan+1j*np.nan)
        one_means=np.full(2*count,np.nan+1j*np.nan)
    else:
        ratio=mean[:-1]/den_mean
        ratio_replicas=replicas[:,:-1]/den_replicas[:,None]
        pair_means,one_means=ratio[:count],ratio[count:]
        estimate=pair_means-one_means[::2]*one_means[1::2]
        connected_replicas=(ratio_replicas[:,:count]
                            -ratio_replicas[:,count::2]*ratio_replicas[:,count+1::2])
        flat=np.concatenate((connected_replicas.real,connected_replicas.imag),axis=-1)
        delta=flat-flat.mean(axis=0)
        covariance=(len(flat)-1)/len(flat)*delta.T@delta
    if not reasons and not all(np.isfinite(value).all() for value in (estimate,connected_replicas,covariance,pair_means,one_means)):
        reasons.append('nonfinite connected-ratio arithmetic')
        estimate[:]=np.nan
        connected_replicas[:]=np.nan
        covariance[:]=np.nan
    return {'estimate':estimate,'jackknife_replicas':connected_replicas,'covariance':covariance,
            'pair_means':pair_means,'one_means':one_means,
            'denominator_mean':den_mean,'denominator_error':den_error,'denominator_snr':den_snr,
            'minimum_denominator_snr':minimum_snr,'valid':not reasons,'invalid_reasons':reasons,
            'block_count':joint['block_count'],'block_size':block_size,'sample_count':den.size}


def fit_influence(one_numerator,pair_numerator,denominator,result,z,mask):
    if not result['valid'] or not np.any(mask):
        return None
    left,right=result['one_means'][::2],result['one_means'][1::2]
    pair_mean=result['pair_means']
    # First-order influence of the complete connected ratio, not merely the
    # uncentered TT numerator. Its block jackknife remains the reported error.
    influence=(pair_numerator-left*one_numerator[...,1::2]-right*one_numerator[...,::2]
               +(2*left*right-pair_mean)*denominator[...,None])/result['denominator_mean']
    basis=1/(2*z[mask]**4)
    trace=np.einsum('csp,p->cs',influence[...,mask],basis.conj())/np.vdot(basis,basis)
    return {name:{'autocorrelation':autocorrelation_ess(value),'split_rhat':split_rhat(value)}
            for name,value in [('real',trace.real),('imag',trace.imag)]}


def inversion_check(model,weights):
    q=_tensor(weights,model.config.device)
    with torch.no_grad():
        plus=model.quantities(q,observables=True)
        minus=model.quantities(-q,observables=True)
    score_plus=complex_delta_score(model,q)
    score_minus=complex_delta_score(model,-q)
    matrix_plus=quaternion_matrix(plus['field'])
    matrix_minus=quaternion_matrix(minus['field'])
    return {'matrix_inverse_max_error':float(abs(matrix_minus-matrix_plus.mH).max()),
            'potential_even_max_error':float(abs(plus['potential']-minus['potential']).max()),
            'haar_even_max_error':float(abs(plus['log_measure']-minus['log_measure']).max()),
            'gamma_odd_max_error':float(abs(plus['gamma']+minus['gamma']).max()),
            'stress_even_max_error':float(abs(plus['stress']-minus['stress']).max()),
            'score_transformation_max_error':float(abs(score_minus-(-score_plus.real+1j*score_plus.imag)).max()),
            'gamma_max_absolute':float(abs(plus['gamma']).max())}


def analyze(path,output=None,block_sizes=(16,32),batch=4):
    started=time.perf_counter()
    if batch<1:
        raise ValueError('batch must be positive')
    path=Path(path)
    output=Path(output) if output else path/'antithetic_analysis'
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('preserve previous analysis; use a new output directory')
    sample_path=path/'samples.npz'
    first_path=path/'stein_analysis'/'observables.npz'
    with np.load(sample_path,allow_pickle=False) as data:
        weights,phase,stress,features=(data[key] for key in ('weights','phase','stress','features'))
        metadata=json.loads(str(data['metadata_json']))
    with np.load(first_path,allow_pickle=False) as data:
        points,z,eligible=(data[key] for key in ('points','z','eligible'))
        saved_plus={key:data[key] for key in ('improved_pair','improved_one')}
        if not np.array_equal(data['phase'],phase):
            raise ValueError('first-control phase samples differ from source ensemble')
    source_protocol_path=path/'stein_analysis'/'protocol.json'
    source_protocol=json.loads(source_protocol_path.read_text(encoding='utf-8'))
    source_digest=hashlib.sha256(sample_path.read_bytes()).hexdigest()
    if source_protocol['raw_sha256']!=source_digest:
        raise ValueError('first-control analysis was made from different raw samples')
    model=SU2Plane(Config(**metadata['config']))
    model.features=features.copy()
    model.b=_tensor(features,model.config.device)
    control=MetricStein(model,points)
    full_stress=stress@control.w.T
    flat_weights=weights.reshape(-1,*weights.shape[2:])
    flat_stress=full_stress.reshape(-1,full_stress.shape[-1])
    output.mkdir(parents=True,exist_ok=True)
    dependencies=('direct_wzw_antithetic.py','direct_wzw_stein.py','direct_wzw_su2.py',
                  'direct_wzw_metric_control.py','direct_wzw_statistics.py','direct_wzw_surfaces.py',
                  'direct_wzw_planar_control.py','direct_wzw_su2_ward.py')
    protocol={'scope':'exact target-inversion pairing on existing NN samples; no new Monte Carlo',
              'source_samples_sha256':source_digest,'source_first_observables_sha256':hashlib.sha256(first_path.read_bytes()).hexdigest(),
              'source_first_protocol_sha256':hashlib.sha256(source_protocol_path.read_bytes()).hexdigest(),
              'source_code_sha256':{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in dependencies},
              'config':metadata['config'],'block_sizes':list(block_sizes),'batch':batch,
              'probes':'unchanged saved first-control probes; same geometric eligible window',
              'denominator':'signed cos(kGamma), not absolute cosine or omitted phase',
              'symmetry':'target inversion only; no assumed spatial reflection symmetry',
              'fit':'same fixed unweighted COMPLEX pole and joint connected block jackknife',
              'minimum_denominator_snr':5.,'independent_sample_count':int(phase.size),
              'symmetry_test_indices':np.linspace(0,len(flat_weights)-1,4,dtype=int).tolist(),
              'symmetry_absolute_tolerance':1e-9,'saved_observable_relative_tolerance':1e-9,
              'known_wzw_inputs':False,'protocol_digest_convention':'utf8_lf',
              'runtime':{'device':model.config.device,'torch':torch.__version__,'numpy':np.__version__,
                         'torch_threads':torch.get_num_threads(),'OPENBLAS_NUM_THREADS':os.environ.get('OPENBLAS_NUM_THREADS')}}
    protocol_bytes=(json.dumps(protocol,sort_keys=True,indent=2)+'\n').encode('utf-8')
    (output/'protocol.json').write_bytes(protocol_bytes)
    snapshot=output/'source_snapshot'
    snapshot.mkdir()
    for name in dependencies:
        content=Path(__file__).with_name(name).read_bytes()
        if hashlib.sha256(content).hexdigest()!=protocol['source_code_sha256'][name]:
            raise RuntimeError('source changed during protocol freeze')
        (snapshot/name).write_bytes(content)
    indices=np.asarray(protocol['symmetry_test_indices'])
    symmetry=inversion_check(model,flat_weights[indices])
    if any(value>protocol['symmetry_absolute_tolerance'] for key,value in symmetry.items() if key.endswith('_error')):
        raise ArithmeticError('required target inversion symmetry failed')
    with torch.no_grad():
        spot=model.quantities(_tensor(flat_weights[indices],model.config.device),observables=True)
    saved_stress_spot=stress.reshape(-1,stress.shape[-1])[indices]
    if not np.allclose(spot['stress'].cpu().numpy(),saved_stress_spot,atol=1e-10,rtol=1e-9):
        raise ArithmeticError('current implementation no longer reproduces saved metric stress')
    if not np.allclose(spot['phase'].cpu().numpy(),phase.ravel()[indices],atol=1e-10,rtol=1e-9):
        raise ArithmeticError('current implementation no longer reproduces saved WZ phase')
    arrays={key:[] for key in ('plus_pair','plus_one','minus_pair','minus_one')}
    maximum_saved_difference=0.
    for start in range(0,len(flat_weights),batch):
        q=flat_weights[start:start+batch]
        delta=complex_delta_score(model,_tensor(q,model.config.device)).cpu().numpy()
        plus=control.controls(q,delta,flat_stress[start:start+batch])
        minus=control.controls(-q,-delta.real+1j*delta.imag,flat_stress[start:start+batch])
        for label,value in (('plus',plus),('minus',minus)):
            for kind in ('pair','one'):
                arrays[label+'_'+kind].append(value['improved_'+kind])
        for kind in ('pair','one'):
            expected=saved_plus['improved_'+kind].reshape(len(flat_weights),-1)[start:start+batch]
            difference=float(np.max(abs(plus['improved_'+kind]-expected)))
            maximum_saved_difference=max(maximum_saved_difference,difference)
            if not np.allclose(plus['improved_'+kind],expected,atol=1e-9,rtol=1e-9):
                raise ArithmeticError('recomputed first-control observable differs from saved source')
        if start==0 or start+batch>=len(flat_weights) or (start+batch)%256==0:
            print(f'antithetic score/control {min(start+batch,len(flat_weights))}/{len(flat_weights)}',flush=True)
    arrays={key:np.concatenate(value).reshape(*phase.shape,-1) for key,value in arrays.items()}
    raw_pair=full_stress[...,::2]*full_stress[...,1::2]
    raw_pair_num,cosine=paired_numerators(phase,raw_pair,raw_pair)
    raw_one_num,_=paired_numerators(phase,full_stress,full_stress)
    improved_pair_num,_=paired_numerators(phase,arrays['plus_pair'],arrays['minus_pair'])
    improved_one_num,_=paired_numerators(phase,arrays['plus_one'],arrays['minus_one'])
    methods={'raw_complex_phase':(phase[...,None]*full_stress,phase[...,None]*raw_pair,phase),
             'first_complex_phase':(phase[...,None]*arrays['plus_one'],phase[...,None]*arrays['plus_pair'],phase),
             'raw_antithetic':(raw_one_num,raw_pair_num,cosine),
             'first_antithetic':(improved_one_num,improved_pair_num,cosine)}
    summary={'protocol_sha256':hashlib.sha256(protocol_bytes).hexdigest(),'symmetry_audit':symmetry,
             'maximum_recomputed_first_observable_difference':maximum_saved_difference,
             'independent_configurations':int(phase.size),'new_configurations_sampled':0,
             'signed_cosine_negative_fraction':float(np.mean(cosine<0)),
             'complex_phase_mean':complex(phase.mean()),'cosine_mean':float(cosine.mean()),
             'denominator_mixing':{name:{'autocorrelation':autocorrelation_ess(trace),'split_rhat':split_rhat(trace)}
                                   for name,trace in [('signed_cosine',cosine),('phase_imaginary',phase.imag)]},
             'blocks':{},'continuum_central_charge_accepted':False}
    for block in block_sizes:
        block_result={}
        for name,(one_num,pair_num,den) in methods.items():
            result=connected_ratio(one_num,pair_num,den,block)
            block_result[name]={'fit_geometric_window':fit_summary(z,result,eligible) if result['valid'] else None,
                                'fit_all_pairs_diagnostic':fit_summary(z,result,np.ones(len(z),bool)) if result['valid'] else None,
                                'denominator_mean':result['denominator_mean'],'denominator_error':result['denominator_error'],
                                'denominator_snr':result['denominator_snr'],'valid':result['valid'],
                                'invalid_reasons':result['invalid_reasons'],'block_count':result['block_count'],
                                'fit_ratio_influence_diagnostics':fit_influence(one_num,pair_num,den,result,z,eligible)}
            np.savez_compressed(output/f'{name}_block{block}.npz',z=z,points=points,eligible=eligible,
                                connected=result['estimate'],replicas=result['jackknife_replicas'],covariance=result['covariance'])
        summary['blocks'][str(block)]=block_result
    np.savez_compressed(output/'observables.npz',**arrays,phase=phase,cosine=cosine,z=z,points=points,eligible=eligible,
                        raw_one_numerator=raw_one_num,raw_pair_numerator=raw_pair_num,
                        improved_one_numerator=improved_one_num,improved_pair_numerator=improved_pair_num)
    summary['elapsed_seconds']=time.perf_counter()-started
    (output/'summary.json').write_text(json.dumps(jsonable(summary),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--block-sizes',type=int,nargs='+',default=[16,32])
    args=parser.parse_args()
    torch.set_num_threads(1)
    result=analyze(args.path,args.output,tuple(args.block_sizes),args.batch)
    print(json.dumps(jsonable(result),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
