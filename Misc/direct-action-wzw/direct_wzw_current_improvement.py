"""Current correction induced by normalized-quaternion NN interpolation.

This computes the missing chain-rule variation locally from spatial field
jets, independently of differentiating the nodal action. It is a finite
regulator construction, not a proof of holomorphicity or continuum WZW.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch

from direct_wzw_su2 import Config,SU2Plane,_tensor,multiply
from direct_wzw_su2_ward import finite_haar_ward,profile
from direct_wzw_ward_summary import jsonable,trace_diagnostics


def right_generator(value,axis):
    generator=torch.zeros_like(value)
    generator[...,axis+1]=.5
    return multiply(value,generator)


def correction(model,weights,values,return_jets=False):
    """Correction to the continuum-current prediction for an affine source.

    If r=sum lambda_i q_i and q=r/|r|, the actual nodal rotation gives
    delta q=f R_a q+Xi_a,mu partial_mu f. Here
    Xi=P_q R_a[sum lambda_i(x_i-x)_mu q_i]/|r|. We integrate its
    kinetic variation and the contraction of the S3 WZ curvature. Continuous
    variation and identity boundary values cancel the Cartan boundary terms.
    """
    if model.config.interpolation!="quaternion":
        raise ValueError("this correction is for normalized quaternion interpolation")
    f=_tensor(values,model.config.device)
    if f.shape!=(len(model.surface.vertices),) or not torch.isfinite(f).all() or torch.any(f[~model.free]!=0):
        raise ValueError("finite nodal source must vanish on the fixed boundary")
    nodes,q,dq,norm=model.field_jet(weights)
    face_nodes=nodes[...,model.faces,:]
    tri=_tensor(model.surface.vertices[model.surface.faces,:2],model.config.device)
    points=torch.einsum("qv,fvm->fqm",model.bary,tri)
    offsets=tri[:,None,:,:]-points[:,:,None,:]
    moment=torch.einsum("qv,fqvm,...fva->...fqma",model.bary,offsets,face_nodes)
    dmoment=torch.einsum("fvn,fqvm,...fva->...fqmna",model.grad,offsets,face_nodes)
    raw=q*norm[...,None]
    eye=torch.eye(2,dtype=q.dtype,device=q.device)
    dmoment=dmoment-eye[...,None]*raw[...,None,None,:]
    draw=torch.einsum("fvn,...fva->...fna",model.grad,face_nodes)
    draw=draw.unsqueeze(-3).expand(*q.shape[:-1],2,4)
    dnorm=(q[...,None,:]*draw).sum(-1)
    df=torch.einsum("fvn,fv->fn",model.grad,f[model.faces])
    results=[]
    jets=[]
    for axis in range(3):
        v=right_generator(moment,axis)
        dv=right_generator(dmoment,axis)
        dot=(q[...,None,:]*v).sum(-1)
        xi=(v-q[...,None,:]*dot[...,None])/norm[...,None,None]
        ddot=(dq.unsqueeze(-3)*v.unsqueeze(-2)).sum(-1)+(q[...,None,None,:]*dv).sum(-1)
        dxi=(dv-dq.unsqueeze(-3)*dot[...,None,None]-q[...,None,None,:]*ddot[...,None])/norm[...,None,None,None]
        dxi-=xi.unsqueeze(-2)*dnorm[...,None,:,None]/norm[...,None,None,None]
        kinetic=(dq.unsqueeze(-3)*dxi).sum((-1,-2))
        # Oriented unit S3 volume evaluated on (xi, partial_x q, partial_y q).
        x,y=dq[...,0,:],dq[...,1,:]
        cross_xy=torch.linalg.cross(x[...,1:],y[...,1:])
        det=(q[...,0,None]*(xi[...,1:]*cross_xy[...,None,:]).sum(-1)
             -xi[...,0]*(q[...,1:]*cross_xy).sum(-1)[...,None]
             +x[...,0,None]*(q[...,None,1:]*torch.linalg.cross(xi[...,1:],y[...,None,1:].expand_as(xi[...,1:]))).sum(-1)
             -y[...,0,None]*(q[...,None,1:]*torch.linalg.cross(xi[...,1:],x[...,None,1:].expand_as(xi[...,1:]))).sum(-1))
        density=model.config.level/(2*math.pi)*model.config.kinetic_factor*kinetic+1j*model.config.level/math.pi*det
        results.append(torch.einsum("f,q,...fq->...",model.area.to(density.dtype),model.quad_weights.to(density.dtype),(density*df[:,None,:]).sum(-1)))
        if return_jets: jets.append((xi,dxi))
    result=torch.stack(results,-1)
    return (result,jets) if return_jets else result


def replay(path,orders=(3,5,7),output=None):
    """First and last each chain: an operator identity, not a mean estimate."""
    path=Path(path)
    out=Path(output) if output else path/"current_improvement"
    if out.exists(): raise FileExistsError("preserve the existing replay evidence")
    out.mkdir(parents=True)
    sources=_freeze_sources(out)
    protocol=dict(scope="representative local-chain-rule identity, no continuum acceptance",
                  orders=list(orders),selection="first and last retained sample of each chain",
                  source_manifest=sources,
                  source_sha256=sources["files_sha256"][Path(__file__).name],
                  archive_sha256=hashlib.sha256((path/"samples.npz").read_bytes()).hexdigest())
    (out/"protocol.json").write_bytes((json.dumps(protocol,indent=2)+"\n").encode())
    with np.load(path/"samples.npz") as data:
        weights=data["weights"][:,[0,-1]].reshape(-1,*data["weights"].shape[2:])
        features=data["features"]
        config=json.loads(str(data["metadata_json"]))["config"]
    summary={}
    arrays={}
    for order in orders:
        config["triangle_order"]=order
        model=SU2Plane(Config(**config))
        model.features=features;model.b=_tensor(features,model.config.device)
        w=_tensor(weights,model.config.device)
        summary[str(order)]={}
        for kind in ("broad","local"):
            f=profile(model,kind)
            raw=finite_haar_ward(model,w,f)
            with torch.no_grad(): improved=correction(model,w,f)
            original=raw["action_variation"]-raw["current_prediction"]
            residual=original-improved
            summary[str(order)][kind]=dict(max_original_variation_defect=float(abs(original).max()),
                max_remaining_variation_defect=float(abs(residual).max()),
                rms_remaining_relative=float(torch.linalg.vector_norm(residual)/torch.linalg.vector_norm(raw["action_variation"])))
            for key,value in (("correction",improved),("original_defect",original),("residual",residual)):
                arrays[f"q{order}_{kind}_{key}"]=value.cpu().numpy()
    np.savez_compressed(out/"replay.npz",**arrays)
    (out/"summary.json").write_text(json.dumps(jsonable(summary),indent=2)+"\n",encoding="utf-8")
    return summary



def joint_improvement_result(original,improved,contact,phase,block_size,
                             minimum_phase_snr=5.,minimum_contact_snr=5.):
    """Joint phase ratios and gated contact ratios for two paired defects.

    The 6x6 covariance packs real[original,improved,contact], then imaginary.
    The normalized 4x4 covariance packs real[original/contact,improved/contact],
    then imaginary. Every ratio is recomputed within each common replicate.
    Validity concerns these denominators only, not continuum physics or mixing.
    """
    from direct_wzw_statistics import reweight
    original,improved,contact,phase=map(np.asarray,(original,improved,contact,phase))
    if phase.ndim!=2 or any(x.shape!=phase.shape for x in (original,improved,contact)):
        raise ValueError("all arrays must have the same (chains,samples) shape")
    if phase.shape[0]<2 or phase.shape[1]<4:
        raise ValueError("at least two chains and four samples per chain required")
    if not np.isfinite(minimum_contact_snr) or minimum_contact_snr<=0:
        raise ValueError("positive finite minimum_contact_snr required")
    result=reweight(np.stack((original,improved,contact),axis=-1),phase,block_size,
                    min_phase_snr=minimum_phase_snr)
    replicas=result.pop("jackknife_replicas")
    estimate=result["estimate"]
    result.update(observable_order=["original_difference","improved_difference","ward_contact"],
                  valid_scope="phase resolution and unnormalized ratio arithmetic only",
                  phase_valid=result["valid"],continuum_current_validated=False)
    contact_covariance=result["covariance"][np.ix_([2,5],[2,5])]
    finite_contact=bool(np.isfinite(estimate[2]) and np.isfinite(replicas[:,2]).all())
    finite_covariance=bool(np.isfinite(contact_covariance).all())
    contact_error=float(np.sqrt(max(float(np.trace(contact_covariance)),0))) if finite_covariance else float("nan")
    if finite_contact and contact_error>0:
        contact_snr=float(abs(estimate[2])/contact_error)
    elif finite_contact and contact_error==0:
        contact_snr=float("inf") if abs(estimate[2])>0 else 0.
    else:
        contact_snr=float("nan")
    finite_replicas=np.abs(replicas[:,2][np.isfinite(replicas[:,2])])
    scale=max(1.,float(finite_replicas.max())) if finite_replicas.size else 1.
    tolerance=8*np.finfo(float).eps*scale
    reasons=list(result["invalid_reasons"])
    if not finite_contact:
        reasons.append("nonfinite contact mean or delete-block replicate")
    if not finite_covariance:
        reasons.append("nonfinite contact covariance")
    if np.isnan(contact_snr) or contact_snr<minimum_contact_snr:
        reasons.append("contact below required signal-to-noise")
    if not finite_contact or abs(estimate[2])<=tolerance or np.any(abs(replicas[:,2])<=tolerance):
        reasons.append("unresolved contact denominator")
    normalized_valid=not reasons
    result.update(normalized_valid=normalized_valid,normalized_invalid_reasons=reasons,
                  contact_snr=contact_snr,contact_error=contact_error,
                  minimum_contact_snr=minimum_contact_snr,
                  normalized_definition="paired defect expectation divided by measured contact expectation",
                  normalized_covariance_order="real[original/contact,improved/contact], then imaginary")
    if normalized_valid:
        result["normalized_estimate"]=estimate[:2]/estimate[2]
        ratios=replicas[:,:2]/replicas[:,2,None]
        packed=np.concatenate((ratios.real,ratios.imag),axis=-1)
        delta=packed-packed.mean(axis=0)
        result["normalized_covariance"]=(len(packed)-1)/len(packed)*delta.T@delta
    else:
        result["normalized_estimate"]=None
        result["normalized_covariance"]=None
        ratios=np.full((len(replicas),2),np.nan+1j*np.nan)
    traces={"phase":trace_diagnostics(phase),
            "weighted_contact":trace_diagnostics(phase*contact)}
    for index,(name,values) in enumerate((("original",original),("improved",improved))):
        traces[name+"_weighted_numerator"]=trace_diagnostics(phase*values)
        if result["phase_valid"]:
            traces[name+"_phase_ratio_influence"]=trace_diagnostics(
                phase*(values-estimate[index])/phase.mean())
        if normalized_valid:
            traces[name+"_contact_ratio_influence"]=trace_diagnostics(
                phase*(values-result["normalized_estimate"][index]*contact)/(phase.mean()*estimate[2]))
    result["trace_diagnostics"]=traces
    raw=dict(joint_estimate=estimate,joint_replicas=replicas,joint_covariance=result["covariance"],
             normalized_replicas=ratios)
    return result,raw


def _freeze_sources(output):
    """Copy local source bytes before numerical evaluation; preserve their hashes."""
    names=("direct_wzw_current_improvement.py","direct_wzw_su2.py",
           "direct_wzw_su2_ward.py","direct_wzw_statistics.py",
           "direct_wzw_surfaces.py","direct_wzw_ward_summary.py")
    source=Path(output)/"source"
    source.mkdir()
    hashes={}
    for name in names:
        data=Path(__file__).resolve().with_name(name).read_bytes()
        hashes[name]=hashlib.sha256(data).hexdigest()
        (source/name).write_bytes(data)
    manifest=dict(capture="local source bytes copied before numerical evaluation",
                  files_sha256=hashes,python=platform.python_version(),numpy=np.__version__,torch=torch.__version__)
    (source/"manifest.json").write_bytes((json.dumps(manifest,sort_keys=True,indent=2)+"\n").encode("utf-8"))
    return manifest


def _checked_input_hashes(path):
    raw_hash=hashlib.sha256((path/"samples.npz").read_bytes()).hexdigest()
    ward_hash=hashlib.sha256((path/"ward_samples.npz").read_bytes()).hexdigest()
    summary_path=path/"ward_summary.json"
    if not summary_path.exists():
        raise ValueError("ward_summary.json must link the saved Ward arrays to this sample archive")
    ward_summary=json.loads(summary_path.read_text(encoding="utf-8"))
    if ward_summary.get("raw_sha256")!=raw_hash:
        raise ValueError("Ward analysis belongs to a different sample archive")
    return raw_hash,ward_hash


def _save_block_analysis(output,kind,original,improved,contact,phase,block_sizes):
    results={}
    for block in block_sizes:
        result,raw=joint_improvement_result(original,improved,contact,phase,block)
        np.savez_compressed(Path(output)/f"{kind}_block{block}.npz",**raw)
        results[str(block)]=result
    return results


def ensemble(path,output=None,batch=8,block_sizes=(16,32,64)):
    path=Path(path)
    out=Path(output) if output else path/"current_improvement_ensemble"
    if out.exists(): raise FileExistsError("preserve the existing ensemble analysis")
    if isinstance(batch,bool) or not isinstance(batch,int) or batch<=0:
        raise ValueError("batch must be a positive integer")
    raw_hash,ward_hash=_checked_input_hashes(path)
    with np.load(path/"samples.npz",allow_pickle=False) as raw:
        weights,phase,features,fields=raw["weights"],raw["phase"],raw["features"],raw["field"]
        config=json.loads(str(raw["metadata_json"]))["config"]
    with np.load(path/"ward_samples.npz",allow_pickle=False) as raw:
        ward={key:raw[key] for key in raw.files}
    if phase.ndim!=2 or weights.shape[:2]!=phase.shape or fields.shape[:2]!=phase.shape:
        raise ValueError("sample, field and phase axes differ")
    if not all(np.isfinite(x).all() for x in (weights,phase,features,fields)):
        raise ValueError("input coefficient, field, feature and phase arrays must be finite")
    out.mkdir(parents=True)
    sources=_freeze_sources(out)
    model=SU2Plane(Config(**config));model.features=features;model.b=_tensor(features,model.config.device)
    profiles={kind:profile(model,kind) for kind in ("broad","local")}
    protocol=dict(scope="finite interpolation-current correction, not continuum current acceptance",config=config,
                  source_run=str(path.resolve()),
                  source_sha256=sources["files_sha256"][Path(__file__).name],source_manifest=sources,
                  raw_sha256=raw_hash,ward_sha256=ward_hash,block_sizes=list(block_sizes),batch=batch,
                  minimum_phase_snr=5.,minimum_contact_snr=5.,
                  profiles={kind:f.tolist() for kind,f in profiles.items()},
                  covariance_order="real[original,improved,contact], then imaginary")
    protocol_text=json.dumps(protocol,sort_keys=True,indent=2)+"\n"
    (out/"protocol.json").write_bytes(protocol_text.encode("utf-8"))
    summary=dict(scope=protocol["scope"],protocol_sha256=hashlib.sha256(protocol_text.encode("utf-8")).hexdigest(),profiles={})
    saved={}
    for kind,f in profiles.items():
        flat=weights.reshape(-1,*weights.shape[2:])
        chunks=[]
        with torch.no_grad():
            for start in range(0,len(flat),batch):
                chunks.append(correction(model,_tensor(flat[start:start+batch],model.config.device),f).cpu().numpy())
        corr=np.concatenate(chunks).reshape(*phase.shape,3)
        insertion=np.einsum("v,...va->...a",f,fields[...,1:])/np.dot(f,f)
        inserted=np.sum(insertion*corr,axis=-1)
        original=ward[kind+"_current_ward_numerator"]-ward[kind+"_haar_ward_numerator"]
        improved=original-inserted
        residual=ward[kind+"_action_variation"]-ward[kind+"_current_prediction"]-corr
        contact=ward[kind+"_ward_contact"]
        if not np.isfinite(residual).all():
            raise ValueError("nonfinite configuration variation residual")
        reconciliation=float(abs(improved-(insertion*residual).sum(-1)).max())
        if not np.allclose(improved,(insertion*residual).sum(-1),rtol=1e-10,atol=1e-11):
            raise ValueError("saved Ward numerators and vector variations are inconsistent")
        item=dict(max_remaining_configuration_variation_defect=float(abs(residual).max()),
                  inserted_residual_reconciliation_error=reconciliation,
                  block_results=_save_block_analysis(out,kind,original,improved,contact,phase,block_sizes))
        summary["profiles"][kind]=item
        saved.update({kind+"_"+k:v for k,v in dict(correction=corr,inserted_correction=inserted,
            original_difference=original,improved_difference=improved,residual=residual,contact=contact).items()})
    np.savez_compressed(out/"samples.npz",**saved,phase=phase)
    (out/"summary.json").write_text(json.dumps(jsonable(summary),indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return summary


def summarize_saved(improvement_path,output=None,block_sizes=(16,32,64),source_run=None):
    """Reanalyze saved corrections only; no NN evaluation or action differentiation."""
    path=Path(improvement_path)
    out=Path(output) if output else path/"statistics_v2"
    if out.exists(): raise FileExistsError("preserve previous statistics; choose a new directory")
    parent_protocol=json.loads((path/"protocol.json").read_text(encoding="utf-8"))
    source=Path(source_run or parent_protocol.get("source_run",path.parent))
    raw_hash,ward_hash=_checked_input_hashes(source)
    if parent_protocol.get("raw_sha256")!=raw_hash or parent_protocol.get("ward_sha256")!=ward_hash:
        raise ValueError("saved correction protocol and input archives differ")
    with np.load(path/"samples.npz",allow_pickle=False) as data:
        saved={key:data[key] for key in data.files}
    with np.load(source/"samples.npz",allow_pickle=False) as data:
        expected_phase=data["phase"]
    phase=saved["phase"]
    if not np.array_equal(phase,expected_phase):
        raise ValueError("saved correction and original phases differ")
    with np.load(source/"ward_samples.npz",allow_pickle=False) as data:
        ward={key:data[key] for key in data.files}
    suffix="_original_difference"
    profiles=sorted(key[:-len(suffix)] for key in saved if key.endswith(suffix))
    if not profiles: raise ValueError("no saved paired correction differences")
    out.mkdir(parents=True)
    sources=_freeze_sources(out)
    protocol=dict(scope="statistics-only reanalysis of saved interpolation corrections; no field reevaluation",
                  parent_directory=str(path.resolve()),source_run=str(source.resolve()),
                  parent_protocol_sha256=hashlib.sha256((path/"protocol.json").read_bytes()).hexdigest(),
                  corrections_sha256=hashlib.sha256((path/"samples.npz").read_bytes()).hexdigest(),
                  raw_sha256=raw_hash,ward_sha256=ward_hash,source_manifest=sources,
                  profiles=profiles,block_sizes=list(block_sizes),minimum_phase_snr=5.,minimum_contact_snr=5.)
    text=json.dumps(protocol,sort_keys=True,indent=2)+"\n"
    (out/"protocol.json").write_bytes(text.encode("utf-8"))
    summary=dict(scope=protocol["scope"],protocol_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),profiles={})
    for kind in profiles:
        original=saved[kind+"_original_difference"];improved=saved[kind+"_improved_difference"]
        contact=ward[kind+"_ward_contact"]
        expected=ward[kind+"_current_ward_numerator"]-ward[kind+"_haar_ward_numerator"]
        if not np.array_equal(original,expected):
            raise ValueError("saved original difference disagrees with Ward inputs")
        if kind+"_contact" in saved and not np.array_equal(saved[kind+"_contact"],contact):
            raise ValueError("saved contact disagrees with Ward inputs")
        summary["profiles"][kind]=dict(
            max_remaining_configuration_variation_defect=float(abs(saved[kind+"_residual"]).max()),
            block_results=_save_block_analysis(out,kind,original,improved,contact,phase,block_sizes))
    (out/"summary.json").write_text(json.dumps(jsonable(summary),indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--output")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--ensemble",action="store_true")
    mode.add_argument("--resummarize",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    operation=summarize_saved if args.resummarize else (ensemble if args.ensemble else replay)
    print(json.dumps(jsonable(operation(args.path,output=args.output)),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
