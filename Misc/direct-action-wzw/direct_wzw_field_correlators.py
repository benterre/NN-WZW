"""Bounded direct matrix-field correlations and an explicit WZ-removed control.

The observable is tr[g(x) g(y)^dagger]/2, evaluated on the actual normalized
quaternion field. Target inversion makes this observable even and Gamma odd,
so exact pairing replaces the denominator by SIGNED cos(k Gamma). The same
positive-measure HMC samples also determine the altered theory with WZ term
removed. Every difference and ratio uses the same delete-block replicates.
No continuum normalization, conformal weight, or CFT correlator is supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from direct_wzw_planar_control import probe_pairs
from direct_wzw_statistics import reweight, autocorrelation_ess, split_rhat
from direct_wzw_su2_ward import jsonable


def protocol_definition():
    return dict(schema=1, observable="tr[g(x)g(y)^dagger]/2; uncentered matrix pair",
                separations=[.75, 1., 1.5],
                angles=[0., float(np.pi/4), float(np.pi/2), float(3*np.pi/4)],
                centres=[[0., 0.], [-.25, -.25], [.25, -.25], [-.25, .25], [.25, .25]],
                block_sizes=[16, 32, 64], minimum_denominator_snr=5.,
                negative_control="same kinetic action and Haar measure, WZ term removed",
                comparison="paired full-WZ minus WZ-removed, no independent-error approximation",
                averaging="equal fixed centres and angles; retain every individual pair",
                symmetry="exact target inversion; signed cosine, never absolute cosine",
                detection_rule="absolute radial paired difference exceeds five block standard errors",
                scope="finite regulated matrix NN correlation; no continuum primary identification")


def point_stencil(n, length, points):
    """Exact barycentric stencil on the saved square's (a,b,c)/(a,c,d) triangles."""
    points=np.asarray(points, dtype=float)
    if not isinstance(n, (int, np.integer)) or n<1 or not np.isfinite(length) or length<=0:
        raise ValueError("positive grid size and length required")
    if points.ndim!=2 or points.shape[-1]!=2 or not np.isfinite(points).all():
        raise ValueError("finite planar points required")
    position=(points+length/2)*(n/length)
    if np.any(position<0) or np.any(position>n):
        raise ValueError("point lies outside the finite square")
    lower=np.minimum(np.floor(position).astype(int), n-1)
    fx,fy=(position-lower).T
    a=lower[:,1]*(n+1)+lower[:,0]
    first=fy<=fx
    ids=np.stack((a, np.where(first,a+1,a+n+2), np.where(first,a+n+2,a+n+1)), -1)
    bary=np.stack((np.where(first,1-fx,1-fy), np.where(first,fx-fy,fx),
                   np.where(first,fy,fy-fx)), -1)
    return ids,bary


def matrix_pair_observables(node_q, n, length, points):
    """Evaluate the nonlinear field at each point, then multiply matrices."""
    node_q=np.asarray(node_q, dtype=float)
    if node_q.shape[-2:]!=((n+1)**2,4) or not np.isfinite(node_q).all():
        raise ValueError("finite saved node quaternions with matching grid required")
    if not np.allclose(np.sum(node_q**2,axis=-1),1.,rtol=0,atol=1e-9):
        raise ValueError("saved node fields are not on SU(2)")
    ids,bary=point_stencil(n,length,points)
    if len(ids)%2:
        raise ValueError("an even number of ordered pair endpoints is required")
    raw=np.einsum("...pva,pv->...pa", node_q[...,ids,:], bary)
    norm=np.linalg.norm(raw,axis=-1,keepdims=True)
    if np.any(norm<=0) or not np.isfinite(norm).all():
        raise ValueError("field interpolation meets a normalization singularity")
    field=raw/norm
    pair=np.einsum("...pa,...pa->...p",field[...,::2,:],field[...,1::2,:])
    if np.any(abs(pair)>1+1e-12):
        raise ArithmeticError("matrix pair violates its configuration-level trace bound")
    return pair


def paired_theory_statistics(observables, phase, block_size, minimum_snr=5.):
    """Full WZ, WZ-removed, paired difference and unpaired complex cross-check."""
    obs=np.asarray(observables, dtype=float)
    phase=np.asarray(phase, dtype=complex)
    if phase.ndim!=2 or obs.ndim!=3 or not obs.shape[-1] or obs.shape[:2]!=phase.shape:
        raise ValueError("observations must have chain, sample, observable axes")
    if not np.isfinite(obs).all() or not np.isfinite(phase).all() or not np.allclose(abs(phase),1.):
        raise ValueError("finite observables and unit WZ phases required")
    if not np.isfinite(minimum_snr) or minimum_snr<=0:
        raise ValueError('positive finite minimum_snr required')
    count=obs.shape[-1]
    cosine=phase.real
    values=np.concatenate((obs*cosine[...,None], cosine[...,None], obs,
                           obs*phase[...,None],phase[...,None]),axis=-1)
    joint=reweight(values,np.ones_like(phase),block_size,min_phase_snr=minimum_snr)
    mean,replicas=joint["estimate"],joint["jackknife_replicas"]
    den,deleted=mean[count],replicas[:,count]
    den_var=(len(deleted)-1)*np.mean(abs(deleted-deleted.mean())**2)
    error=float(np.sqrt(den_var))
    snr=float(abs(den)/error) if error>0 else (float("inf") if abs(den)>0 else 0.)
    tolerance=8*np.finfo(float).eps*max(1.,float(abs(deleted).max()))
    reasons=[] if joint['valid'] else ['invalid joint block statistics']
    if not np.isfinite(den) or not np.isfinite(deleted).all() or not np.isfinite(error) or np.isnan(snr):
        reasons.append('nonfinite signed denominator arithmetic')
    if abs(den)<=tolerance or np.any(abs(deleted)<=tolerance):
        reasons.append("zero full or delete-block signed denominator")
    if snr<minimum_snr:
        reasons.append("signed denominator below required signal-to-noise")
    raw_den,raw_deleted=mean[-1],replicas[:,-1]
    raw_error=float(np.sqrt((len(deleted)-1)*np.mean(abs(raw_deleted-raw_deleted.mean())**2)))
    raw_snr=float(abs(raw_den)/raw_error) if raw_error>0 else (float("inf") if abs(raw_den)>0 else 0.)
    raw_valid=(joint['valid'] and np.isfinite(raw_den) and np.isfinite(raw_deleted).all()
               and np.isfinite(raw_error) and raw_snr>=minimum_snr and abs(raw_den)>tolerance
               and np.all(abs(raw_deleted)>tolerance))
    def transform(x):
        removed=x[...,count+1:2*count+1]
        full=(x[...,:count]/x[...,count,None]) if not reasons else np.full_like(removed,np.nan)
        raw=(x[...,2*count+1:-1]/x[...,-1,None]) if raw_valid else np.full_like(removed,np.nan)
        return np.concatenate((full,removed,full-removed,raw),axis=-1)
    estimate=transform(mean)
    draws=transform(replicas)
    flat=np.concatenate((draws.real,draws.imag),axis=-1)
    delta=flat-flat.mean(axis=0)
    covariance=(len(draws)-1)/len(draws)*delta.T@delta
    primary_indices=np.r_[np.arange(3*count),np.arange(4*count,7*count)]
    if not reasons and (not np.isfinite(estimate[:3*count]).all()
                        or not np.isfinite(draws[:,:3*count]).all()
                        or not np.isfinite(covariance[np.ix_(primary_indices,primary_indices)]).all()):
        reasons.append("nonfinite final observable or covariance")
    raw_indices=np.r_[np.arange(3*count,4*count),np.arange(7*count,8*count)]
    if raw_valid and (not np.isfinite(estimate[3*count:]).all()
                      or not np.isfinite(draws[:,3*count:]).all()
                      or not np.isfinite(covariance[np.ix_(raw_indices,raw_indices)]).all()):
        raw_valid=False
    return dict(estimate=estimate, jackknife_replicas=draws,covariance=covariance,
                observable_count=count, sections=["full_WZ_inversion_paired","WZ_removed",
                                                 "full_minus_removed","full_WZ_unpaired_check"],
                covariance_order="all real sections then all imaginary sections",
                signed_denominator=den,signed_denominator_error=error,signed_denominator_snr=snr,
                unpaired_denominator=raw_den,unpaired_denominator_snr=raw_snr,
                unpaired_crosscheck_valid=raw_valid,valid=not reasons,invalid_reasons=reasons,
                block_size=block_size,block_count=joint["block_count"],sample_count=phase.size)


def analyze(path,output=None):
    path=Path(path)
    output=Path(output) if output else path/"field_correlators_v1"
    if output.exists():
        raise FileExistsError("preserve existing evidence; choose a new output directory")
    raw_path=path/"samples.npz"
    with np.load(raw_path,allow_pickle=False) as data:
        metadata=json.loads(str(data["metadata_json"]))
        config=metadata["config"]
        if config["interpolation"]!="quaternion":
            raise ValueError("this evaluator is for normalized-quaternion interpolation only")
        if config["device"]!="cpu":
            raise ValueError("this research continuation requires archived CPU ensembles")
        node_q,phase=data["field"],data["phase"]
    output.mkdir(parents=True)
    source_dir=output/"source"
    source_dir.mkdir()
    sources={}
    for filename in ("direct_wzw_field_correlators.py","direct_wzw_planar_control.py",
                     "direct_wzw_statistics.py","direct_wzw_su2_ward.py",
                     "direct_wzw_surfaces.py","direct_wzw_su2.py"):
        content=Path(__file__).with_name(filename).read_bytes()
        (source_dir/filename).write_bytes(content)
        sources[filename]=hashlib.sha256(content).hexdigest()
    protocol=protocol_definition()
    protocol.update(raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                    source_run=str(path.resolve()), source_manifest=sources, config=config,
                    sampling_seed=metadata.get("seed"), device="cpu",python=platform.python_version(),
                    numpy=np.__version__)
    text=json.dumps(protocol,sort_keys=True,indent=2)+"\n"
    (output/"protocol.json").write_bytes(text.encode("utf-8"))
    points,z,groups,centres=probe_pairs(protocol)
    observable=matrix_pair_observables(node_q,config["n"],config["length"],points)
    angular=np.stack([observable[...,np.all(groups==(ir,ia),axis=1)].mean(-1)
                     for ir in range(3) for ia in range(4)],-1)
    radial=np.stack([observable[...,groups[:,0]==ir].mean(-1) for ir in range(3)],-1)
    vector=np.concatenate((observable,angular,radial),axis=-1)
    np.savez_compressed(output/"observables.npz",pair=observable,angular=angular,radial=radial,
                        phase=phase,points=points,z=z,groups=groups,centres=centres)
    summary=dict(scope=protocol["scope"],protocol_sha256=hashlib.sha256(text.encode()).hexdigest(),
                 sections=None,vector_order="60 individual pairs, 12 centre-averaged angles, 3 radial averages",
                 block_results={},mixing={},continuum_primary_identified=False)
    for block in protocol["block_sizes"]:
        result=paired_theory_statistics(vector,phase,block,protocol["minimum_denominator_snr"])
        np.savez_compressed(output/f"block{block}.npz",**{k:result[k] for k in
                            ("estimate","jackknife_replicas","covariance")})
        summary["sections"]=result["sections"]
        count=vector.shape[-1]
        errors=np.sqrt(np.maximum(np.diag(result["covariance"]),0))
        rows=[]
        for ir,r in enumerate(protocol["separations"]):
            index=count-3+ir
            rows.append(dict(separation=r, **{
                name:dict(value=result["estimate"][section*count+index],
                          real_standard_error=errors[section*count+index],
                          imaginary_standard_error=errors[(4+section)*count+index])
                for section,name in enumerate(result["sections"])}))
        result={k:v for k,v in result.items() if k not in ("estimate","jackknife_replicas","covariance")}
        result["radial_results"]=rows
        summary["block_results"][str(block)]=result
    cosine=phase.real
    summary['denominator_mixing']={name:dict(autocorrelation=autocorrelation_ess(trace),split_rhat=split_rhat(trace))
                                   for name,trace in [('signed_cosine',cosine),('phase_imaginary',phase.imag)]}
    denominator=cosine.mean()
    if abs(denominator)>8*np.finfo(float).eps:
        full=(radial*cosine[...,None]).mean((0,1))/denominator
        removed=radial.mean((0,1))
        for ir,r in enumerate(protocol["separations"]):
            full_influence=cosine*(radial[...,ir]-full[ir])/denominator
            difference_influence=full_influence-(radial[...,ir]-removed[ir])
            summary["mixing"][str(r)]={name:dict(autocorrelation=autocorrelation_ess(trace),
                split_rhat=split_rhat(trace)) for name,trace in
                (("full_WZ_ratio_influence",full_influence),("paired_difference_influence",difference_influence))}
    (output/"summary.json").write_bytes((json.dumps(jsonable(summary),indent=2,allow_nan=False)+"\n").encode())
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--output")
    args=parser.parse_args()
    print(json.dumps(jsonable(analyze(args.path,args.output)),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
