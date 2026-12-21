"""Independent saved-data replay of matrix-field observables and block ratios."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from direct_wzw_field_correlators import paired_theory_statistics
from direct_wzw_statistics import autocorrelation_ess, split_rhat
from direct_wzw_su2_ward import jsonable


def literal_ratio(obs, phase):
    cosine=phase.real
    full=np.mean(obs*cosine[:,None],axis=0)/np.mean(cosine)
    removed=np.mean(obs,axis=0)
    unpaired=np.mean(obs*phase[:,None],axis=0)/np.mean(phase)
    return np.concatenate((full,removed,full-removed,unpaired))


def literal_delete_masks(obs,phase,block):
    """Delete actual boolean masks; no calls to the production block helpers."""
    chains,samples=phase.shape
    if samples%block:
        raise ValueError('this audit requires complete blocks')
    draws=[]
    for chain in range(chains):
        for start in range(0,samples,block):
            keep=np.ones(phase.shape,bool)
            keep[chain,start:start+block]=False
            draws.append(literal_ratio(obs[keep],phase[keep]))
    draws=np.asarray(draws)
    packed=np.concatenate((draws.real,draws.imag),axis=-1)
    centered=packed-packed.mean(axis=0)
    covariance=(len(draws)-1)/len(draws)*centered.T@centered
    estimate=literal_ratio(obs.reshape(-1,obs.shape[-1]),phase.ravel())
    return estimate,draws,covariance


def independent_pauli_pairs(nodes,n,length,points):
    """Search physical triangles, solve affine weights, then multiply 2x2 matrices."""
    axis=np.linspace(-length/2,length/2,n+1)
    vertices=np.array([(x,y) for y in axis for x in axis])
    faces=[]
    for iy in range(n):
        for ix in range(n):
            a=iy*(n+1)+ix
            faces.extend(((a,a+1,a+n+2),(a,a+n+2,a+n+1)))
    faces=np.asarray(faces)
    triangles=vertices[faces]
    lower,upper=triangles.min(axis=1),triangles.max(axis=1)
    pauli=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
    matrices=[]
    for point in points:
        candidates=np.flatnonzero(np.all(point>=lower-1e-12,axis=1)&np.all(point<=upper+1e-12,axis=1))
        for index in candidates:
            weights=np.linalg.solve(np.vstack((triangles[index].T,np.ones(3))),np.r_[point,1.])
            if np.min(weights)>=-1e-12:
                field=np.einsum('v,...va->...a',weights,nodes[...,faces[index],:])
                field/=np.linalg.norm(field,axis=-1,keepdims=True)
                matrices.append(field[...,0,None,None]*np.eye(2)+1j*np.einsum('...a,aij->...ij',field[...,1:],pauli))
                break
        else:
            raise AssertionError('no physical triangle contains a saved probe')
    matrices=np.stack(matrices,axis=-3)
    product=matrices[...,::2,:,:]@matrices[...,1::2,:,:].conj().swapaxes(-1,-2)
    return np.trace(product,axis1=-2,axis2=-1)/2


def audit(path,output=None):
    path=Path(path)
    original=path/'field_correlators_v1'
    output=Path(output) if output else path/'field_correlators_stats_v2'
    if output.exists():
        raise FileExistsError('preserve previous audit outputs')
    protocol=json.loads((original/'protocol.json').read_text())
    raw_path=path/'samples.npz'
    if hashlib.sha256(raw_path.read_bytes()).hexdigest()!=protocol['raw_sha256']:
        raise ValueError('frozen raw sample digest mismatch')
    for name,digest in protocol['source_manifest'].items():
        if hashlib.sha256((original/'source'/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('frozen source archive mismatch')
    with np.load(original/'observables.npz',allow_pickle=False) as data:
        arrays={key:data[key] for key in data.files}
    obs=np.concatenate((arrays['pair'],arrays['angular'],arrays['radial']),axis=-1)
    phase=arrays['phase']
    output.mkdir(parents=True)
    source_dir=output/'source'
    source_dir.mkdir()
    dependencies=set(protocol['source_manifest'])|{'direct_wzw_field_audit.py','test_direct_wzw_field_correlators.py'}
    manifest={}
    for name in sorted(dependencies):
        content=Path(__file__).with_name(name).read_bytes()
        (source_dir/name).write_bytes(content)
        manifest[name]=hashlib.sha256(content).hexdigest()
    audit_protocol={'scope':'independent saved-array replay, no new field sampling or fit choice',
                    'original_protocol_sha256':hashlib.sha256((original/'protocol.json').read_bytes()).hexdigest(),
                    'source_observables_sha256':hashlib.sha256((original/'observables.npz').read_bytes()).hexdigest(),
                    'raw_sha256':protocol['raw_sha256'],'source_manifest':manifest,
                    'block_sizes':protocol['block_sizes'],'absolute_tolerance':1e-10,
                    'pauli_sample_indices':np.linspace(0,phase.size-1,8,dtype=int).tolist()}
    encoded=(json.dumps(audit_protocol,sort_keys=True,indent=2)+'\n').encode()
    (output/'protocol.json').write_bytes(encoded)
    with np.load(raw_path,allow_pickle=False) as raw:
        if not np.array_equal(raw['phase'],phase):
            raise ValueError('saved field analysis phases differ from source')
        selected=raw['field'].reshape(-1,*raw['field'].shape[-2:])[audit_protocol['pauli_sample_indices']]
    config=protocol['config']
    matrix=independent_pauli_pairs(selected,config['n'],config['length'],arrays['points'])
    expected=arrays['pair'].reshape(-1,arrays['pair'].shape[-1])[audit_protocol['pauli_sample_indices']]
    result={'protocol_sha256':hashlib.sha256(encoded).hexdigest(),
            'independent_pauli_max_error':float(np.max(abs(matrix-expected))),
            'blocks':{},'denominator_mixing':{name:{'autocorrelation':autocorrelation_ess(trace),'split_rhat':split_rhat(trace)}
                                           for name,trace in [('signed_cosine',phase.real),('phase_imaginary',phase.imag)]}}
    for block in protocol['block_sizes']:
        current=paired_theory_statistics(obs,phase,block,protocol['minimum_denominator_snr'])
        independent=literal_delete_masks(obs,phase,block)
        with np.load(original/f'block{block}.npz',allow_pickle=False) as frozen:
            differences={}
            for key,value in zip(('estimate','jackknife_replicas','covariance'),independent):
                differences[key+'_independent_max_error']=float(np.max(abs(frozen[key]-value)))
                differences[key+'_repaired_max_error']=float(np.max(abs(frozen[key]-current[key])))
                if not np.isfinite(frozen[key]).all():
                    raise ArithmeticError('nonfinite frozen field statistics')
        differences['current_valid']=current['valid']
        differences['signed_denominator_snr']=current['signed_denominator_snr']
        result['blocks'][str(block)]=differences
    errors=[result['independent_pauli_max_error']]+[v for row in result['blocks'].values() for k,v in row.items() if k.endswith('_max_error')]
    result['pass']=max(errors)<audit_protocol['absolute_tolerance'] and all(row['current_valid'] for row in result['blocks'].values())
    (output/'summary.json').write_bytes((json.dumps(jsonable(result),indent=2,allow_nan=False)+'\n').encode())
    if not result['pass']:
        raise AssertionError('independent field audit failed')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',type=Path,nargs='+')
    args=parser.parse_args()
    for path in args.paths:
        print(path,json.dumps(jsonable(audit(path)),indent=2,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
