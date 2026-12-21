"""Observed-overlap diagnostic from fixed-rule to geometric matrix NN action.

The positive proposal is the archived Haar times exp(-S_Q) measure. The new
weight is exp(S_Q-S_geo-i*k*Gamma_geo). No exact CFT observable enters. The
archive cannot certify the importance weight's second moment: near an old
quadrature point S_Q can grow faster than the integrated S_geo. Block errors
below describe the observed sample only, not a reliable target error bound.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import wzw_progress

from direct_wzw_geometric_wz import (adaptive_wz, exp_nodes, load_archive,
                                      DEFAULT_ORDERS, sha)


def serial(value):
    if isinstance(value,np.ndarray): return serial(value.tolist())
    if isinstance(value,np.generic): return serial(value.item())
    if isinstance(value,complex): return {'real':serial(value.real),'imag':serial(value.imag)}
    if isinstance(value,float) and not np.isfinite(value): return None
    if isinstance(value,dict): return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [serial(v) for v in value]
    return value


def dump(path,value):
    Path(path).write_bytes((json.dumps(serial(value),indent=2,sort_keys=True,allow_nan=False)+'\n').encode())


def radial_observable(mesh,nodes,separations=(.75,1.,1.5)):
    """Independent triangle search, then direct normalized matrix-pair trace."""
    centres=np.array([[0.,0.],[-.25,-.25],[.25,-.25],[-.25,.25],[.25,.25]])
    angles=np.arange(4)*np.pi/4
    vertices=mesh['vertices'][mesh['faces'],:2]
    matrices=np.concatenate((vertices.transpose(0,2,1),np.ones((len(vertices),1,3))),axis=1)
    inverse=np.linalg.inv(matrices)
    def field(point):
        bary=np.einsum('fij,j->fi',inverse,np.r_[point,1.])
        indices=np.flatnonzero(np.all(bary>=-2e-12,axis=1))
        if not len(indices): raise ValueError('observable point outside the saved mesh')
        i=indices[0];raw=bary[i]@nodes[mesh['faces'][i]]
        norm=np.linalg.norm(raw)
        if not np.isfinite(norm) or norm<=0: raise ValueError('undefined interpolated observable')
        return raw/norm
    values=[]
    for radius in separations:
        pairs=[]
        for centre in centres:
            for angle in angles:
                delta=radius/2*np.array([np.cos(angle),np.sin(angle)])
                pairs.append(field(centre+delta)@field(centre-delta))
        values.append(np.mean(pairs))
    return np.asarray(values)


def joint_ratios(observables,log_amplitudes,phases,block_size,minimum_snr=5.):
    """Joint complex ratio jackknife with independent log shifts per theory.

    This is arithmetic and observed-denominator validation only. Kish counts
    ignore autocorrelation and unobserved tails; they are not effective draws.
    """
    obs=np.asarray(observables,dtype=float)
    logs=np.asarray(log_amplitudes,dtype=float)
    phase=np.asarray(phases,dtype=complex)
    if obs.ndim!=3 or logs.ndim!=3 or phase.shape!=logs.shape or obs.shape[:2]!=logs.shape[:2]:
        raise ValueError('expected chain, sample, observable/theory axes')
    if not all(np.isfinite(x).all() for x in (obs,logs,phase)) or not np.allclose(abs(phase),1.,atol=1e-12,rtol=0):
        raise ValueError('finite observations/log weights and unit phases required')
    chains,samples,theories=logs.shape
    if isinstance(block_size,bool) or not isinstance(block_size,(int,np.integer)) or block_size<1 or samples%block_size:
        raise ValueError('positive integer block size must divide each chain')
    if min(chains,samples,theories,obs.shape[-1])<1 or chains*samples//block_size<4:
        raise ValueError('at least four nonempty equal blocks required')
    if not np.isfinite(minimum_snr) or minimum_snr<=0: raise ValueError('positive finite SNR gate required')
    shift=logs.max(axis=(0,1));amplitude=np.exp(logs-shift)
    weight=amplitude*phase
    blocks=chains*samples//block_size;count=chains*samples
    bn=(weight[...,None]*obs[:,:,None,:]).reshape(blocks,block_size,theories,-1).sum(1)
    bd=weight.reshape(blocks,block_size,theories).sum(1)
    numerator=bn.sum(0);denominator=bd.sum(0)
    deleted=denominator-bd
    den_draw=deleted/(count-block_size)
    den_error=np.sqrt((blocks-1)*np.mean(abs(den_draw-den_draw.mean(0))**2,axis=0))
    den_mean=denominator/count
    snr=np.divide(abs(den_mean),den_error,out=np.full(theories,np.inf),where=den_error>0)
    snr[(den_error==0)&(abs(den_mean)==0)]=0.
    tolerance=8*np.finfo(float).eps*amplitude.sum((0,1))
    valid=(snr>=minimum_snr)&(abs(denominator)>tolerance)&np.all(abs(deleted)>tolerance,axis=0)
    estimate=np.full((theories,obs.shape[-1]),np.nan+1j*np.nan)
    replicas=np.full((blocks,theories,obs.shape[-1]),np.nan+1j*np.nan)
    for i in np.flatnonzero(valid):
        estimate[i]=numerator[i]/denominator[i]
        replicas[:,i]=(numerator[i]-bn[:,i])/deleted[:,i,None]
    packed=np.concatenate((replicas.real.reshape(blocks,-1),replicas.imag.reshape(blocks,-1)),axis=1)
    centred=packed-packed.mean(0)
    covariance=(blocks-1)/blocks*centred.T@centred
    accepted=np.flatnonzero(np.repeat(valid,obs.shape[-1]))
    accepted=np.r_[accepted,accepted+theories*obs.shape[-1]]
    if (np.any(valid & ~np.isfinite(estimate).all(-1))
            or not np.isfinite(covariance[np.ix_(accepted,accepted)]).all()):
        raise ArithmeticError('nonfinite accepted ratio or covariance')
    kish=amplitude.sum((0,1))**2/(amplitude*amplitude).sum((0,1))
    return dict(estimate=estimate,replicas=replicas,covariance=covariance,valid=valid,
        denominator_scaled_mean=den_mean,denominator_scaled_error=den_error,denominator_snr=snr,
        log_amplitude_shift=shift,kish_observed_count=kish,
        maximum_observed_normalized_amplitude=amplitude.max((0,1))/amplitude.sum((0,1)),
        block_size=int(block_size),block_count=blocks,sample_count=count,
        variance_guaranteed=False,continuum_validated=False)


def run(archive,output,samples_per_chain=64,blocks=(4,8,16),progress=None):
    archive=Path(archive);output=Path(output)
    if output.exists(): raise FileExistsError('preserve existing evidence; choose a new output')
    data,metadata,_,mesh=load_archive(archive)
    chains,total=data['weights'].shape[:2]
    if metadata['config']['device']!='cpu' or metadata['config']['measure']!='haar' or metadata['config']['triangle_order']!=5:
        raise ValueError('this diagnostic is restricted to the audited CPU Haar order-five proposals')
    if samples_per_chain<1 or total%samples_per_chain: raise ValueError('selection count must divide archived chain length')
    stride=total//samples_per_chain
    indices=np.arange(samples_per_chain)*stride+stride//2
    # Predetermined bin midpoints avoid choosing favourable fields or reusing
    # the first/last configurations in the initial geometric repair audit.
    names=(Path(__file__).name,'direct_wzw_geometric_wz.py','wzw_progress.py')
    source={name:(Path(wzw_progress.__file__) if name == 'wzw_progress.py' else Path(__file__).with_name(name)).read_bytes() for name in names}
    output.mkdir(parents=True);(output/'source').mkdir()
    for name,raw in source.items(): (output/'source'/name).write_bytes(raw)
    config=metadata['config'];level=config['level']
    protocol=dict(scope='Finite archived-sample geometric full-action overlap diagnostic',
        source_sha256={k:hashlib.sha256(v).hexdigest() for k,v in source.items()},
        input_archive=str(archive.resolve()),input_archive_sha256=sha(archive/'samples.npz'),input_protocol_sha256=sha(archive/'protocol.json'),
        original_source_hashes=metadata['source_sha256'],config=config,
        selected_indices=indices,chains=chains,selection='middle retained state in each equal temporal bin',
        quadrature_orders=DEFAULT_ORDERS,phase_tolerance=1e-7,gradient_tolerance=1e-7,
        separations=[.75,1.,1.5],centres=[[0,0],[-.25,-.25],[.25,-.25],[-.25,.25],[.25,.25]],angles='0, pi/4, pi/2, 3pi/4',
        theories=['geometric_full','geometric_WZ_removed','old_full','old_WZ_removed'],
        primary='unpaired complex ratios; no symmetry averaging',block_sizes=blocks,minimum_denominator_snr=5.,
        source_capture='before any selected-field evaluation or measured weight',
        importance_variance_guaranteed=False,continuum_or_central_charge_validated=False,
        runtime={'python':platform.python_version(),'numpy':np.__version__,'device':'cpu'})
    dump(output/'protocol.json',protocol)
    obs=np.empty((chains,samples_per_chain,3));delta=np.empty((chains,samples_per_chain))
    phase=np.empty((chains,samples_per_chain),complex);history=[]
    with (progress.task('Geometric reweight fields',total=chains*samples_per_chain,unit='fields') if progress else nullcontext(None)) as task:
        for chain in range(chains):
            for j,index in enumerate(indices):
                started=time.perf_counter();nodes=exp_nodes(data['features']@data['weights'][chain,index])
                result=adaptive_wz(mesh,nodes,level,kinetic_factor=config['kinetic_factor'])
                record={'chain':chain,'sample':int(index),'converged':result['converged'],
                        'history':result['history'],'seconds':time.perf_counter()-started}
                history.append(record);dump(output/'integration_progress.json',history)
                if not result['converged']:
                    dump(output/'failure.json',dict(status='UNRESOLVED',reason='one selected field did not converge',field=record))
                    raise ArithmeticError('geometric integration failed; do not discard or replace this field')
                obs[chain,j]=radial_observable(mesh,nodes)
                delta[chain,j]=result['kinetic']-config['kinetic_factor']*data['kinetic'][chain,index]
                phase[chain,j]=result['phase']
                # Preserve each completed value; interrupted runs have evidence,
                # but are never silently treated as a smaller selected ensemble.
                np.savez_compressed(output/f'field_{chain}_{int(index)}.npz',observable=obs[chain,j],
                    delta_kinetic=delta[chain,j],phase=phase[chain,j],nodes=nodes)
                if task is not None: task.advance()
    old_phase=data['phase'][:,indices]
    logs=np.stack((-delta,-delta,np.zeros_like(delta),np.zeros_like(delta)),-1)
    phases=np.stack((phase,np.ones_like(phase),old_phase,np.ones_like(phase)),-1)
    np.savez_compressed(output/'observations.npz',observable=obs,log_amplitudes=logs,phases=phases,indices=indices)
    summary=dict(protocol_sha256=sha(output/'protocol.json'),raw_sha256=sha(output/'observations.npz'),
        delta_kinetic_range=[delta.min(),delta.max()],maximum_phase_change=abs(phase-old_phase).max(),
        integration_all_converged=True,variance_guaranteed=False,scientific_status='OBSERVED_OVERLAP_DIAGNOSTIC_ONLY',blocks={})
    for block in blocks:
        if samples_per_chain%block or chains*samples_per_chain//block<4: continue
        result=joint_ratios(obs,logs,phases,block)
        paired=result['replicas'][:,0]-result['replicas'][:,2]
        diff=result['estimate'][0]-result['estimate'][2]
        err=np.sqrt((len(paired)-1)*np.mean((paired.real-paired.real.mean(0))**2,axis=0))
        result['geometric_minus_old']=diff;result['observed_paired_real_error']=err
        np.savez_compressed(output/f'block{block}.npz',**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
        summary['blocks'][str(block)]={k:v for k,v in result.items() if k not in ('replicas','covariance')}
    dump(output/'summary.json',summary)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--samples-per-chain',type=int,default=64)
    args=parser.parse_args()
    from wzw_progress import progress_run
    with progress_run('NN WZW full-action diagnostic',description='CPU geometric action on archived matrix fields') as progress:
        result=run(args.archive,args.output,args.samples_per_chain,progress=progress)
        close_started=time.perf_counter()
    dump(args.output/'progress.json',dict(session_status=progress.session_status,close_seconds=time.perf_counter()-close_started))
    print(json.dumps(serial(result),indent=2,allow_nan=False))
