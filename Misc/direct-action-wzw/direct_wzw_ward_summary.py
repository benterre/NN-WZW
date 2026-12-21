"""Paired, jointly reweighted Ward summaries from saved observables only.

No autograd, new field sampling, current recalibration or CFT benchmark is
performed.  The finite Haar Ward numerator is retained separately from the
paired current-minus-Haar difference.  Contact-normalized ratios are recomputed
inside each delete-block replicate so common fluctuations are retained.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from direct_wzw_statistics import autocorrelation_ess, reweight, split_rhat


def jsonable(value):
    if isinstance(value,np.ndarray): return jsonable(value.tolist())
    if isinstance(value,np.generic): return jsonable(value.item())
    if isinstance(value,complex): return {'real':jsonable(value.real),'imag':jsonable(value.imag)}
    if isinstance(value,float) and not np.isfinite(value): return None
    if isinstance(value,dict): return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [jsonable(v) for v in value]
    return value


def complex_jackknife_covariance(replicas):
    replicas=np.asarray(replicas)
    flat=np.stack((replicas.real,replicas.imag),axis=-1)
    delta=flat-flat.mean(axis=0)
    return (len(flat)-1)/len(flat)*delta.T@delta


def scalar_summary(estimate,replicas):
    covariance=complex_jackknife_covariance(replicas)
    return {'estimate':estimate,'covariance_real_imag':covariance,
            'standard_error_real_imag':np.sqrt(np.maximum(np.diag(covariance),0))}


def trace_diagnostics(values):
    values=np.asarray(values)
    out={}
    for name,part in (('real',values.real),('imag',values.imag)):
        if not np.isfinite(part).all():
            out[name]={'valid':False,'reason':'nonfinite ratio influence'}
            continue
        constant=bool(np.all(part==part.flat[0]))
        out[name]={'autocorrelation':autocorrelation_ess(part),
                   'split_rhat':split_rhat(part),'constant_trace':constant,
                   'valid_for_mixing_diagnosis':not constant}
    return out


def paired_ward_result(haar,current,contact,phase,block_size,
                       minimum_phase_snr=5.,minimum_contact_snr=5.):
    """Return joint statistics; inputs all have (chains,samples) shape.

    The paired difference equals O*(delta S-current prediction) for the saved
    conventions.  Its sign is current_ward_numerator - haar_ward_numerator.
    """
    haar,current,contact,phase=map(np.asarray,(haar,current,contact,phase))
    if phase.ndim!=2 or any(a.shape!=phase.shape for a in (haar,current,contact)):
        raise ValueError('all four arrays must have the same (chains,samples) shape')
    if phase.shape[0]<2 or phase.shape[1]<4:
        raise ValueError('at least two chains and four samples per chain required')
    if minimum_contact_snr<=0 or not np.isfinite(minimum_contact_snr):
        raise ValueError('positive finite contact SNR threshold required')
    difference=current-haar
    joint=reweight(np.stack((haar,current,difference,contact),axis=-1),phase,block_size,
                   min_phase_snr=minimum_phase_snr)
    estimate,replicas=joint['estimate'],joint['jackknife_replicas']
    labels=('finite_haar_ward','current_ward','paired_difference','ward_contact')
    out={key:scalar_summary(estimate[i],replicas[:,i]) for i,key in enumerate(labels)}
    out.update(block_size=block_size,block_count=joint['block_count'],sample_count=joint['sample_count'],
               phase_mean=joint['phase_mean'],phase_snr=joint['phase_snr'],
               phase_standard_error=joint['phase_error'],phase_valid=joint['valid'],
               phase_invalid_reasons=joint['invalid_reasons'],
               uncertainty_method='joint delete-one-contiguous-block jackknife',
               joint_covariance_order='real[haar,current,difference,contact], then imaginary',
               joint_covariance=joint['covariance'])
    contact_covariance=out['ward_contact']['covariance_real_imag']
    contact_error=float(np.sqrt(max(np.trace(contact_covariance),0)))
    contact_snr=float(abs(estimate[3])/contact_error) if contact_error>0 else (float('inf') if abs(estimate[3])>0 else 0.)
    tolerance=np.finfo(float).eps*8*max(1.,float(np.max(np.abs(replicas[:,3]))))
    reasons=list(joint['invalid_reasons'])
    if not np.isfinite(estimate[3]) or not np.isfinite(replicas[:,3]).all():
        reasons.append('nonfinite contact mean or delete-block replicate')
    if contact_snr<minimum_contact_snr:
        reasons.append('contact below required signal-to-noise')
    if abs(estimate[3])<=tolerance or np.any(np.abs(replicas[:,3])<=tolerance):
        reasons.append('unresolved contact denominator')
    valid=not reasons
    normalized={'valid':valid,'invalid_reasons':reasons,'contact_snr':contact_snr,
                'minimum_contact_snr':minimum_contact_snr,
                'definition':'<currentWard-haarWard>_phase / <ward_contact>_phase'}
    if valid:
        ratio=estimate[2]/estimate[3]
        ratio_replicas=replicas[:,2]/replicas[:,3]
        normalized.update(scalar_summary(ratio,ratio_replicas))
    else:
        ratio=complex(np.nan,np.nan)
        ratio_replicas=np.full(len(replicas),ratio)
    out['contact_normalized_difference']=normalized
    # These are actual weighted traces, not unweighted observables used as a
    # proxy. Ratio influence traces retain their fluctuating denominators.
    traces={label+'_weighted_numerator':trace_diagnostics(phase*value)
            for label,value in zip(labels,(haar,current,difference,contact))}
    traces['phase']=trace_diagnostics(phase)
    if joint['valid']:
        influence=phase*(difference-estimate[2])/phase.mean()
        traces['paired_difference_ratio_influence']=trace_diagnostics(influence)
    if valid:
        normalized_influence=phase*(difference-ratio*contact)/(phase.mean()*estimate[3])
        traces['contact_normalized_ratio_influence']=trace_diagnostics(normalized_influence)
    out['trace_diagnostics']=traces
    raw={'joint_estimate':estimate,'joint_replicas':replicas,
         'joint_covariance':joint['covariance'],'difference':difference,
         'weighted_difference':phase*difference,'contact_ratio_replicas':ratio_replicas}
    return out,raw


def analyze(path,block_sizes=(16,32,64),output=None):
    path=Path(path)
    output=Path(output) if output else path/'ward_paired_analysis'
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('preserve previous analysis; select a new output directory')
    ward_path,sample_path=path/'ward_samples.npz',path/'samples.npz'
    with np.load(ward_path,allow_pickle=False) as saved:
        ward={key:saved[key] for key in saved.files}
    with np.load(sample_path,allow_pickle=False) as samples:
        phase=samples['phase']
    suffix='_haar_ward_numerator'
    profiles=sorted(key[:-len(suffix)] for key in ward if key.endswith(suffix))
    if not profiles:
        raise ValueError('no saved finite-Haar Ward profiles found')
    output.mkdir(parents=True,exist_ok=True)
    protocol={'scope':'paired Ward analysis from existing samples; no new autograd or sampling',
              'profiles':profiles,'block_sizes':list(block_sizes),
              'paired_sign':'current_ward_numerator minus haar_ward_numerator',
              'normalization':'ratio to measured contact; jointly recomputed in every delete-block replicate',
              'minimum_phase_snr':5.,'minimum_contact_snr':5.,'protocol_digest_convention':'utf8_lf',
              'ward_data_sha256':hashlib.sha256(ward_path.read_bytes()).hexdigest(),
              'phase_data_sha256':hashlib.sha256(sample_path.read_bytes()).hexdigest(),
              'analysis_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'known_c_or_current_benchmark_used':False}
    text=json.dumps(protocol,sort_keys=True,indent=2)+'\n'
    (output/'protocol.json').write_bytes(text.encode('utf-8'))
    result={'scope':'finite-regulator Ward defect, not conformal Ward certification',
            'protocol_sha256':hashlib.sha256(text.encode()).hexdigest(),
            'source_directory':str(path),'phase_shape':phase.shape,'profiles':{}}
    for profile in profiles:
        haar=ward[profile+'_haar_ward_numerator']
        current=ward[profile+'_current_ward_numerator']
        contact=ward[profile+'_ward_contact']
        blocks={}
        for block in block_sizes:
            summary,raw=paired_ward_result(haar,current,contact,phase,block)
            np.savez_compressed(output/f'{profile}_block{block}.npz',**raw,phase=phase)
            blocks[str(block)]=summary
        result['profiles'][profile]=blocks
    (output/'summary.json').write_text(json.dumps(jsonable(result),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--block-sizes',type=int,nargs='+',default=[16,32,64])
    args=parser.parse_args()
    result=analyze(args.path,tuple(args.block_sizes),args.output)
    for profile,blocks in result['profiles'].items():
        for block,value in blocks.items():
            print(profile,block,'paired',value['paired_difference'],
                  'contact-normalized',value['contact_normalized_difference'])


if __name__=='__main__':
    main()
