"""Finite translation Ward diagnostic for a direct matrix NN on the plane.

At an interior node choose V_v=(I-q_v q_v^T) C_v with C_v the centered
spatial difference contracted with an external displacement xi. Since C_v
excludes q_v, its product-S3 Haar divergence is -3 sum_v q_v.C_v.
The kinetic variation splits into metric response, interpolation remainder,
and a convective divergence containing internal face jumps. The latter two
are retained. An inferred ratio near one checks the finite Ward identity;
it does not alone establish continuum stress normalization or chirality.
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

from direct_wzw_su2 import Config,SU2Plane,_tensor
from direct_wzw_field_correlators import point_stencil
from direct_wzw_statistics import reweight,autocorrelation_ess,split_rhat
from direct_wzw_su2_ward import jsonable


def displacement(model,width):
    xy=model.surface.vertices[:,:2]
    if not np.isfinite(width) or width<=0:
        raise ValueError("positive displacement width required")
    envelope=np.prod(np.cos(np.pi*xy/model.config.length),axis=-1)
    envelope*=np.exp(-np.sum((xy-np.array([.75,0.]))**2,axis=-1)/(2*width**2))
    envelope[~model.free]=0
    return np.stack((envelope,np.zeros_like(envelope)),axis=-1)


def nodal_translation(model,node_q,xi):
    """A tangent vector field on product SU(2), and its exact Haar divergence."""
    n=model.config.n;h=model.config.length/n
    source=_tensor(xi,model.config.device)
    if source.shape!=(len(model.free),2) or not torch.isfinite(source).all() or torch.any(source[~model.free]!=0):
        raise ValueError("finite external displacement must vanish at boundary nodes")
    ids=np.flatnonzero(model.free)
    centre=(source[ids,0,None]*(node_q[...,ids+1,:]-node_q[...,ids-1,:])
            +source[ids,1,None]*(node_q[...,ids+n+1,:]-node_q[...,ids-n-1,:]))/(2*h)
    dot=(node_q[...,ids,:]*centre).sum(-1)
    velocity=torch.zeros_like(node_q)
    velocity[...,ids,:]=centre-node_q[...,ids,:]*dot[...,None]
    return velocity,-3*dot.sum(-1)


def point_variation(model,node_q,velocity,points):
    ids,bary=point_stencil(model.config.n,model.config.length,points)
    bary=_tensor(bary,model.config.device)
    raw=torch.einsum("...pva,pv->...pa",node_q[...,ids,:],bary)
    draw=torch.einsum("...pva,pv->...pa",velocity[...,ids,:],bary)
    norm=torch.linalg.vector_norm(raw,dim=-1,keepdim=True)
    q=raw/norm
    variation=(draw-q*(q*draw).sum(-1,keepdim=True))/norm
    observable=(q[...,0,:]*q[...,1,:]).sum(-1)-1
    contact=(variation[...,0,:]*q[...,1,:]+q[...,0,:]*variation[...,1,:]).sum(-1)
    return observable,contact


def translation_terms(model,weights,xi,points=((-0.75,0.),(.75,0.)),check_action=True):
    """Independent spatial-jet split, optionally compared with nodal action AD."""
    if model.config.interpolation!="quaternion" or model.config.measure!="haar":
        raise ValueError("this Ward identity requires normalized interpolation and nodal Haar")
    nodes,q,dq,rho=model.field_jet(weights)
    velocity,divergence=nodal_translation(model,nodes,xi)
    source=_tensor(xi,model.config.device)
    raw_v=torch.einsum("lv,...fva->...fla",model.bary,velocity[...,model.faces,:])
    d_raw_v=torch.einsum("fvn,...fva->...fna",model.grad,velocity[...,model.faces,:]).unsqueeze(-3)
    d_raw=torch.einsum("fvn,...fva->...fna",model.grad,nodes[...,model.faces,:]).unsqueeze(-3)
    t=(q[...,None,:]*d_raw).sum(-1)/rho[...,None]
    dot=(q*raw_v).sum(-1)
    variation=(raw_v-q*dot[...,None])/rho[...,None]
    d_dot=(dq*raw_v[...,None,:]).sum(-1)+(q[...,None,:]*d_raw_v).sum(-1)
    d_variation=(d_raw_v-dq*dot[...,None,None]-q[...,None,:]*d_dot[...,None])/rho[...,None,None]
    d_variation-=variation[...,None,:]*t[...,None]
    gram=torch.einsum("...na,...ma->...nm",dq,dq)
    second=(-dq[..., :,None,:]*t[...,None,:,None]-dq[...,None,:,:]*t[..., :,None,None]
            -q[...,None,None,:]*gram[...,None])
    xi_q=torch.einsum("lv,fvm->flm",model.bary,source[model.faces])
    d_xi=torch.einsum("fvn,fvm->fnm",model.grad,source[model.faces])
    d_pull=(torch.einsum("fnm,...flma->...flna",d_xi,dq)
            +torch.einsum("flm,...flnma->...flna",xi_q,second))
    d_error=d_variation-d_pull
    norm2=gram.diagonal(dim1=-2,dim2=-1).sum(-1)
    div_xi=d_xi.diagonal(dim1=-2,dim2=-1).sum(-1)
    coefficient=model.config.kinetic_factor*model.config.level/(2*math.pi)
    metric=coefficient*model.integrate(torch.einsum("...flnm,fnm->...fl",gram,d_xi)-.5*norm2*div_xi[:,None])
    interpolation=coefficient*model.integrate((dq*d_error).sum((-1,-2)))
    convective=coefficient*model.integrate(
        torch.einsum("flm,...flna,...flnma->...fl",xi_q,dq,second)+.5*norm2*div_xi[:,None])
    kinetic=coefficient*model.integrate((dq*d_variation).sum((-1,-2)))
    determinant=torch.linalg.det(torch.stack((q,variation,dq[...,0,:],dq[...,1,:]),dim=-2))
    gamma_curvature=model.integrate(determinant)/math.pi
    observable,contact=point_variation(model,nodes,velocity,points)
    out=dict(observable=observable,contact=contact,haar_divergence=divergence,
             metric=metric,interpolation=interpolation,convective_face=convective,
             kinetic_spatial=kinetic,gamma_curvature=gamma_curvature)
    if check_action:
        independent_nodes=nodes.detach().requires_grad_(True)
        action=model.quantities(weights,node_quaternions=independent_nodes)
        d_kin,=torch.autograd.grad(action["kinetic"].sum(),independent_nodes,retain_graph=True)
        d_gamma,=torch.autograd.grad(action["gamma"].sum(),independent_nodes)
        out.update(kinetic_action_ad=model.config.kinetic_factor*(d_kin*velocity).sum((-1,-2)),
                   gamma_action_ad=(d_gamma*velocity).sum((-1,-2)))
    if not all(torch.isfinite(value).all() for value in out.values()):
        raise ValueError("translation variation meets nonfinite chart or quadrature arithmetic")
    return {key:value.detach() for key,value in out.items()}


def summarize_terms(arrays,phase,level,block):
    """Exact inversion pairing, with joint phase and normalization denominators."""
    phase=np.asarray(phase,dtype=complex)
    if phase.ndim!=2 or not np.isfinite(phase).all() or not np.allclose(abs(phase),1.,rtol=1e-6,atol=1e-8):
        raise ValueError("finite chain/sample unit WZ phases required")
    if not np.isfinite(level) or level<=0:
        raise ValueError("positive finite action level required")
    required=("observable","contact","haar_divergence","metric","interpolation","convective_face","gamma_action_ad")
    for key in required:
        value=np.asarray(arrays[key])
        if value.shape!=phase.shape or np.iscomplexobj(value) or not np.isfinite(value).all():
            raise ValueError("translation inputs must be finite real arrays matching the phases")
    o=arrays["observable"];cosine=phase.real
    weighted=np.stack((arrays["contact"]*cosine,o*arrays["haar_divergence"]*cosine,
        o*arrays["metric"]*cosine,o*arrays["interpolation"]*cosine,
        o*arrays["convective_face"]*cosine,o*level*arrays["gamma_action_ad"]*phase.imag,
        cosine),axis=-1)
    result=reweight(weighted,np.ones_like(phase),block,min_phase_snr=5.)
    mean,rep=result["estimate"].real,result["jackknife_replicas"].real
    def cov(x):return (len(x)-1)/len(x)*(x-x.mean(0)).T@(x-x.mean(0))
    phase_error=float(np.sqrt(cov(rep)[-1,-1]))
    phase_snr=abs(mean[-1])/phase_error if phase_error>0 else (float("inf") if mean[-1] else 0.)
    metric_error=float(np.sqrt(cov(rep)[2,2]))
    metric_snr=abs(mean[2])/metric_error if metric_error>0 else (float("inf") if mean[2] else 0.)
    phase_valid=(phase_snr>=5 and abs(mean[-1])>1e-14 and np.all(abs(rep[:,-1])>1e-14))
    ratio_valid=(phase_valid and metric_snr>=5 and abs(mean[2])>1e-14 and np.all(abs(rep[:,2])>1e-14))
    def numerator(x):return x[...,0]+x[...,1]-x[...,3]-x[...,4]+x[...,5]
    ward=(numerator(mean)-mean[2])/mean[-1] if phase_valid else np.nan
    ward_rep=(numerator(rep)-rep[:,2])/rep[:,-1] if phase_valid else np.full(len(rep),np.nan)
    z=numerator(mean)/mean[2] if ratio_valid else np.nan
    z_rep=numerator(rep)/rep[:,2] if ratio_valid else np.full(len(rep),np.nan)
    means=mean[:-1]/mean[-1] if phase_valid else np.full(6,np.nan)
    normalized_rep=rep[:,:-1]/rep[:,-1,None] if phase_valid else np.full((len(rep),6),np.nan)
    terms=["contact","haar_divergence_insertion","metric_insertion","interpolation_insertion",
           "convective_face_insertion","WZ_insertion_with_Ward_sign"]
    full=np.column_stack((normalized_rep,ward_rep,z_rep))
    covariance=cov(full)
    terms_valid=(phase_valid and np.isfinite(means).all() and np.isfinite(normalized_rep).all()
                 and np.isfinite(covariance[:6,:6]).all())
    ward_valid=(phase_valid and np.isfinite(ward) and np.isfinite(ward_rep).all()
                and np.isfinite(covariance[-2,-2]) and covariance[-2,-2]>=0)
    if ratio_valid and (not np.isfinite(z) or not np.isfinite(z_rep).all() or not np.isfinite(covariance[-1,-1])):
        ratio_valid=False
    summary=dict(terms=dict(zip(terms,means)),finite_ward_residual=ward,
        finite_ward_real_standard_error=float(np.sqrt(covariance[-2,-2])) if ward_valid else None,
        finite_metric_ward_ratio=z if ratio_valid else None,
        finite_metric_ratio_standard_error=float(np.sqrt(covariance[-1,-1])) if ratio_valid else None,
        signed_phase_mean=mean[-1],signed_phase_snr=phase_snr,metric_denominator_snr=metric_snr,
        phase_valid=bool(phase_valid),ward_statistics_valid=bool(ward_valid),terms_statistics_valid=bool(terms_valid),
        normalization_ratio_valid=bool(ratio_valid),
        block_size=block,block_count=len(rep),continuum_stress_normalization_validated=False,
        interpretation="finite Haar identity with regulator and measure terms retained")
    traces={"signed_phase":phase.real}
    if ward_valid:
        ward_numerator=weighted[...,0]+weighted[...,1]-weighted[...,2]-weighted[...,3]-weighted[...,4]+weighted[...,5]
        traces["finite_Ward_ratio_influence"]=(ward_numerator-ward*phase.real)/mean[-1]
    if ratio_valid:
        numerator_trace=weighted[...,0]+weighted[...,1]-weighted[...,3]-weighted[...,4]+weighted[...,5]
        traces["metric_normalization_ratio_influence"]=(numerator_trace-z*weighted[...,2])/mean[2]
    summary["mixing"]={name:dict(autocorrelation=autocorrelation_ess(trace),split_rhat=split_rhat(trace) if trace.shape[0]>=2 else None)
                       for name,trace in traces.items()}
    return summary,dict(covariance=covariance,jackknife_replicas=full,
                        weighted_numerators=weighted)


def analyze(path,output=None,batch=16):
    path=Path(path);out=Path(output) if output else path/"translation_ward_v1"
    if out.exists():raise FileExistsError("preserve existing evidence; select a new output")
    with np.load(path/"samples.npz",allow_pickle=False) as data:
        weights,features,phase=(data[key] for key in ("weights","features","phase"))
        metadata=json.loads(str(data["metadata_json"]))
    if metadata["config"]["device"]!="cpu":raise ValueError("CPU archives required")
    out.mkdir(parents=True);(out/"source").mkdir()
    names=[Path(__file__).name,"direct_wzw_su2.py","direct_wzw_surfaces.py",
           "direct_wzw_field_correlators.py","direct_wzw_planar_control.py",
           "direct_wzw_su2_ward.py","direct_wzw_statistics.py"]
    sources={}
    for name in names:
        content=Path(__file__).with_name(name).read_bytes()
        (out/"source"/name).write_bytes(content);sources[name]=hashlib.sha256(content).hexdigest()
    protocol=dict(config=metadata["config"],seed=metadata["seed"],source_manifest=sources,
        runtime=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,device="cpu",torch_threads=torch.get_num_threads()),
        raw_sha256=hashlib.sha256((path/"samples.npz").read_bytes()).hexdigest(),
        points=[[-.75,0.],[.75,0.]],profile_widths=[1.,2.],block_sizes=[16,32,64],
        minimum_phase_and_metric_snr=5.,known_cft_inputs=False,
        purpose="finite translation/metric Ward with Haar and regulator terms; not continuum normalization")
    text=json.dumps(protocol,sort_keys=True,indent=2)+"\n"
    (out/"protocol.json").write_bytes(text.encode())
    model=SU2Plane(Config(**metadata["config"]));model.features=features;model.b=_tensor(features)
    flat=weights.reshape(-1,*weights.shape[2:])
    summary=dict(protocol_sha256=hashlib.sha256(text.encode()).hexdigest(),profiles={})
    stored={"phase":phase}
    for width in protocol["profile_widths"]:
        xi=displacement(model,width);chunks=[]
        for start in range(0,len(flat),batch):
            values=translation_terms(model,_tensor(flat[start:start+batch]),xi)
            chunks.append({k:v.cpu().numpy() for k,v in values.items()})
        arrays={key:np.concatenate([part[key] for part in chunks]).reshape(phase.shape) for key in chunks[0]}
        key=f"width{width:g}"
        stored.update({key+"_"+k:v for k,v in arrays.items()})
        item=dict(max_kinetic_ad_discrepancy=float(abs(arrays["kinetic_spatial"]-arrays["kinetic_action_ad"]).max()),
            max_spatial_partition_discrepancy=float(abs(arrays["kinetic_spatial"]-arrays["metric"]-arrays["interpolation"]-arrays["convective_face"]).max()),
            max_WZ_quadrature_Stokes_discrepancy=float(abs(arrays["gamma_curvature"]-arrays["gamma_action_ad"]).max()),
            block_results={})
        for block in protocol["block_sizes"]:
            result,raw=summarize_terms(arrays,phase,model.config.level,block)
            item["block_results"][str(block)]=result
            np.savez_compressed(out/f"{key}_block{block}.npz",**raw)
        summary["profiles"][key]=item
        print(key,"completed",flush=True)
    np.savez_compressed(out/"terms.npz",**stored)
    (out/"summary.json").write_bytes((json.dumps(jsonable(summary),indent=2,allow_nan=False)+"\n").encode())
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("path");parser.add_argument("--output")
    args=parser.parse_args();torch.set_num_threads(1)
    print(json.dumps(jsonable(analyze(args.path,args.output)),indent=2,allow_nan=False))


if __name__=="__main__":main()
