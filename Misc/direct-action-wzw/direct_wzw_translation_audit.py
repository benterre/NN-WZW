"""Independent saved-term replay of the finite translation Ward analysis.

This module uses literal boolean deletion masks and explicit complex inversion
pairing. It imports no production statistics or action routines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


TERM_NAMES=('contact','haar_divergence_insertion','metric_insertion',
            'interpolation_insertion','convective_face_insertion','WZ_insertion_with_Ward_sign')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def serial(value):
    if isinstance(value,np.ndarray):return serial(value.tolist())
    if isinstance(value,np.generic):return serial(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    if isinstance(value,dict):return {key:serial(item) for key,item in value.items()}
    if isinstance(value,(tuple,list)):return [serial(item) for item in value]
    return value


def covariance(draws):
    centered=draws-draws.mean(axis=0)
    return (len(draws)-1)/len(draws)*centered.T@centered


def independent_weighted_terms(arrays,phase,level):
    """Construct the WZ component by explicitly averaging both complex phases."""
    observable=arrays['observable']
    a=observable*level*arrays['gamma_action_ad']
    wz=.5*((-1j*a)*phase+(1j*a)*phase.conj())
    if np.max(abs(wz.imag))>1e-13:
        raise ArithmeticError('inversion-paired WZ component did not become real')
    weighted=np.stack((arrays['contact']*phase.real,
                       observable*arrays['haar_divergence']*phase.real,
                       observable*arrays['metric']*phase.real,
                       observable*arrays['interpolation']*phase.real,
                       observable*arrays['convective_face']*phase.real,wz.real,phase.real),axis=-1)
    even=arrays['contact']+observable*(arrays['haar_divergence']-arrays['kinetic_action_ad'])
    explicit_ward=.5*(phase*(even-1j*a)+phase.conj()*(even+1j*a))
    spatial_ward=weighted[...,0]+weighted[...,1]-weighted[...,2]-weighted[...,3]-weighted[...,4]+weighted[...,5]
    return weighted,float(np.max(abs(explicit_ward-spatial_ward)))


def literal_block_replay(weighted,block,minimum_snr):
    chains,samples=weighted.shape[:2]
    if samples%block:
        raise ValueError('independent audit requires complete equal blocks')
    mean=weighted.mean(axis=(0,1))
    replicas=[]
    for chain in range(chains):
        for start in range(0,samples,block):
            keep=np.ones((chains,samples),bool)
            keep[chain,start:start+block]=False
            replicas.append(weighted[keep].mean(axis=0))
    replicas=np.asarray(replicas)
    raw_cov=covariance(replicas)
    def gate(index):
        variance=raw_cov[index,index]
        error=float(np.sqrt(variance))
        snr=abs(mean[index])/error if error else (float('inf') if mean[index] else 0.)
        valid=(np.isfinite(variance) and variance>=0 and snr>=minimum_snr
               and abs(mean[index])>1e-14 and np.all(abs(replicas[:,index])>1e-14))
        return bool(valid),float(snr),error
    phase_valid,phase_snr,phase_error=gate(6)
    metric_valid,metric_snr,metric_error=gate(2)
    ratio_valid=phase_valid and metric_valid
    def transform(x):
        numerator=x[...,0]+x[...,1]-x[...,3]-x[...,4]+x[...,5]
        if phase_valid:
            normalized=x[...,:6]/x[...,6,None]
            ward=(numerator-x[...,2])/x[...,6]
        else:
            normalized=np.full(x.shape[:-1]+(6,),np.nan)
            ward=np.full(x.shape[:-1],np.nan)
        ratio=numerator/x[...,2] if ratio_valid else np.full(x.shape[:-1],np.nan)
        return np.concatenate((normalized,ward[...,None],ratio[...,None]),axis=-1)
    estimate=transform(mean)
    draws=transform(replicas)
    cov=covariance(draws)
    contributions=None
    if ratio_valid:
        indices=np.array([0,1,3,4,5])
        signs=np.array([1.,1.,-1.,-1.,1.])
        values=mean[indices]*signs/mean[2]
        samples=replicas[:,indices]*signs/replicas[:,2,None]
        errors=np.sqrt(np.diag(covariance(samples)))
        labels=('contact_over_metric','haar_over_metric','minus_interpolation_over_metric',
                'minus_convective_face_over_metric','WZ_over_metric')
        contributions={key:{'value':float(value),'paired_standard_error':float(error)}
                       for key,value,error in zip(labels,values,errors)}
    return dict(estimate=estimate,replicas=draws,covariance=cov,raw_means=mean,
                phase_valid=phase_valid,ratio_valid=ratio_valid,
                phase_snr=phase_snr,phase_error=phase_error,metric_snr=metric_snr,metric_error=metric_error,
                relative_contributions=contributions)


def array_difference(reference,observed):
    if reference.shape!=observed.shape or not np.array_equal(np.isnan(reference),np.isnan(observed)):
        raise AssertionError('shape or allowed invalid-ratio NaN pattern differs')
    if np.isinf(reference).any() or np.isinf(observed).any():
        raise ArithmeticError('infinite statistic in translation output')
    finite=np.isfinite(reference)
    difference=observed[finite]-reference[finite]
    return dict(max_absolute=float(np.max(abs(difference))) if difference.size else 0.,
                relative_norm=float(np.linalg.norm(difference)/max(np.linalg.norm(reference[finite]),1e-300)))


def audit(path):
    path=Path(path)
    folder=path/'translation_ward_v1'
    destination=folder/'independent_audit.json'
    if destination.exists():
        raise FileExistsError('preserve the previous independent audit')
    protocol_path=folder/'protocol.json'
    summary_path=folder/'summary.json'
    terms_path=folder/'terms.npz'
    protocol=json.loads(protocol_path.read_text())
    summary=json.loads(summary_path.read_text())
    if digest(protocol_path)!=summary['protocol_sha256']:
        raise ValueError('analysis protocol digest mismatch')
    if digest(path/'samples.npz')!=protocol['raw_sha256']:
        raise ValueError('raw ensemble digest mismatch')
    for name,sha in protocol['source_manifest'].items():
        if digest(folder/'source'/name)!=sha:
            raise ValueError('frozen source digest mismatch: '+name)
    with np.load(terms_path,allow_pickle=False) as data:
        arrays={key:data[key] for key in data.files}
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ArithmeticError('nonfinite source translation terms')
    phase=arrays.pop('phase')
    if phase.ndim!=2 or not np.allclose(abs(phase),1.,atol=1e-8,rtol=1e-6):
        raise ValueError('unit chain/sample phases required')
    with np.load(path/'samples.npz',allow_pickle=False) as raw:
        if not np.array_equal(phase,raw['phase']):
            raise ValueError('saved analysis phase differs from original ensemble')
    audit_source=Path(__file__).read_bytes()
    (folder/'source'/'independent_translation_audit.py').write_bytes(audit_source)
    result={'scope':'finite Ward-assisted ratio audit; no continuum stress normalization or new sampling',
            'audit_source_sha256':hashlib.sha256(audit_source).hexdigest(),
            'protocol_sha256':digest(protocol_path),'terms_sha256':digest(terms_path),
            'source_hashes_valid':True,'input_arrays_finite':True,'sample_count':phase.size,'profiles':{}}
    for profile,original in summary['profiles'].items():
        data={key[len(profile)+1:]:value for key,value in arrays.items() if key.startswith(profile+'_')}
        if not data or any(value.shape!=phase.shape or np.iscomplexobj(value) for value in data.values()):
            raise ValueError('profile term shape mismatch')
        weighted,ward_pair_error=independent_weighted_terms(data,phase,protocol['config']['level'])
        if not np.isfinite(weighted).all():
            raise ArithmeticError('nonfinite independently weighted translation terms')
        profile_result={'explicit_complex_WZ_pairing_max_error':float(np.max(abs(weighted[...,5]-data['observable']*protocol['config']['level']*data['gamma_action_ad']*phase.imag))),
                        'explicit_action_Ward_pairing_max_error':ward_pair_error,'blocks':{}}
        for block in protocol['block_sizes']:
            saved=original['block_results'][str(block)]
            replay=literal_block_replay(weighted,block,protocol['minimum_phase_and_metric_snr'])
            if replay['phase_valid']!=saved['phase_valid'] or replay['ratio_valid']!=saved['normalization_ratio_valid']:
                raise AssertionError('independent denominator gate differs')
            with np.load(folder/f'{profile}_block{block}.npz',allow_pickle=False) as raw:
                errors={'weighted_numerators':array_difference(weighted,raw['weighted_numerators']),
                        'replicas':array_difference(replay['replicas'],raw['jackknife_replicas']),
                        'covariance':array_difference(replay['covariance'],raw['covariance'])}
                if not np.isfinite(raw['jackknife_replicas'][:,:7]).all() or not np.isfinite(raw['covariance'][:7,:7]).all():
                    raise ArithmeticError('non-ratio NaN or infinity in a required finite Ward result')
                if replay['ratio_valid'] and not np.isfinite(raw['jackknife_replicas']).all():
                    raise ArithmeticError('valid normalization ratio contains a NaN')
            saved_estimate=np.array([saved['terms'][name] for name in TERM_NAMES]+
                                   [saved['finite_ward_residual'],saved['finite_metric_ward_ratio'] if saved['finite_metric_ward_ratio'] is not None else np.nan])
            errors['estimate']=array_difference(replay['estimate'],saved_estimate)
            if any(error['max_absolute']>1e-9 and error['relative_norm']>1e-9 for error in errors.values()):
                raise AssertionError('literal replay differs from frozen statistics')
            profile_result['blocks'][str(block)]={'errors':errors,'phase_valid':replay['phase_valid'],
                'normalization_ratio_valid':replay['ratio_valid'],'signed_phase_snr':replay['phase_snr'],
                'metric_denominator_snr':replay['metric_snr'],
                'finite_ward_assisted_ratio':replay['estimate'][-1],
                'finite_ward_assisted_ratio_error':float(np.sqrt(replay['covariance'][-1,-1])),
                'finite_ward_residual':replay['estimate'][-2],
                'finite_ward_error':float(np.sqrt(replay['covariance'][-2,-2])),
                'normalized_terms':{name:{'value':replay['estimate'][index],'paired_standard_error':float(np.sqrt(replay['covariance'][index,index]))} for index,name in enumerate(TERM_NAMES)},
                'relative_contributions':replay['relative_contributions']}
        result['profiles'][profile]=profile_result
    result['pass']=all(profile['explicit_action_Ward_pairing_max_error']<1e-9 and profile['explicit_complex_WZ_pairing_max_error']<1e-12 for profile in result['profiles'].values())
    destination.write_bytes((json.dumps(serial(result),indent=2,allow_nan=False)+'\n').encode())
    if not result['pass']:
        raise AssertionError('complex Ward pairing audit failed')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',type=Path,nargs='+')
    args=parser.parse_args()
    for path in args.paths:
        print(path,json.dumps(serial(audit(path)),indent=2,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
