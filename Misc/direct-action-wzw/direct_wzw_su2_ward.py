"""Finite Haar Ward identities and independently defined current defects.

The exact finite identity uses a right rotation of each nodal SU(2) variable.
Its vector field has zero Haar divergence. The continuum current prediction
is evaluated separately; their discrepancy is a regulator diagnostic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from direct_wzw_su2 import Config, SU2Plane, _tensor, currents_from_quaternion, multiply
from direct_wzw_statistics import reweight, autocorrelation_ess, split_rhat


def profile(model, kind="broad"):
    xy=model.surface.vertices[:,:2]
    length=model.config.length
    values=np.prod(np.cos(np.pi*xy/length),axis=1)
    if kind=="local":
        values*=np.exp(-8*np.sum(xy**2,axis=1)/length**2)
    elif kind!="broad":
        raise ValueError("profile must be broad or local")
    values[~model.free]=0
    return values


def finite_haar_ward(model, weights, values):
    """Return a dimensionless integrated Ward numerator and current defect.

    O_a=sum_v f_v q_va / sum_v f_v^2. Right rotation is
    g_v -> g_v exp(i alpha f_v sigma_a/2). The exact Ward identity is
    <sum_a(delta_a O_a - O_a delta_a S_E)>=0. No expected central
    charge, correlator or quantum shift enters either side.
    """
    if model.config.interpolation!="quaternion":
        raise ValueError("nodal rotation test currently requires quaternion interpolation")
    f=_tensor(values,model.config.device)
    if f.shape!=(len(model.surface.vertices),) or torch.any(f[~model.free]!=0):
        raise ValueError("profile must vanish on all fixed boundary vertices")
    node_q=model.field_jet(weights)[0].detach().requires_grad_(True)
    result=model.quantities(weights,node_quaternions=node_q)
    gkin,=torch.autograd.grad(result["kinetic"].sum(),node_q,retain_graph=True)
    gwz,=torch.autograd.grad(result["gamma"].sum(),node_q)
    action_gradient=model.config.kinetic_factor*gkin+1j*model.config.level*gwz
    variations=[]
    for axis in range(3):
        generator=torch.zeros_like(node_q)
        generator[...,axis+1]=f/2
        variations.append(multiply(node_q,generator))
    tangent=torch.stack(variations,-2)
    delta_s=(action_gradient[...,None,:]*tangent).sum((-3,-1))
    norm=(f*f).sum()
    if not torch.isfinite(norm) or norm<=0:
        raise ValueError("Ward profile must have finite positive norm")
    insertion=(f[...,None]*node_q[...,1:]).sum(-2)/norm
    delta_o=3*(f*f*node_q[...,0]).sum(-1)/(2*norm)
    exact_numerator=delta_o-(insertion*delta_s).sum(-1)
    # Separate continuum prediction from the same spatial current, with no
    # differentiation of the finite action. Dbar f is the exact FE derivative.
    _,q,dq,_=model.field_jet(weights)
    a,_=currents_from_quaternion(q,dq)
    j=1j*model.config.level*(a[...,0,:]-1j*a[...,1,:])/2
    df=torch.einsum("fvd,fv->fd",model.grad,f[model.faces])
    dbar=(df[:,0]+1j*df[:,1])/2
    predicted=(-1j/np.pi)*torch.einsum("f,q,...fqa,f->...a",
        model.area.to(j.dtype),model.quad_weights.to(j.dtype),j,dbar)
    predicted_numerator=delta_o-(insertion*predicted).sum(-1)
    defect=delta_s-predicted
    return {"haar_ward_numerator":exact_numerator.detach(),
            "current_ward_numerator":predicted_numerator.detach(),
            "ward_contact":delta_o.detach(),
            "action_variation":delta_s.detach(),
            "current_prediction":predicted.detach(),
            "current_defect_squared":(abs(defect)**2).sum(-1).detach(),
            "action_variation_squared":(abs(delta_s)**2).sum(-1).detach()}


def jsonable(value):
    if isinstance(value,np.ndarray): return jsonable(value.tolist())
    if isinstance(value,np.generic): return jsonable(value.item())
    if isinstance(value,complex): return {"real":jsonable(value.real),"imag":jsonable(value.imag)}
    if isinstance(value,float) and not np.isfinite(value): return None
    if isinstance(value,dict): return {k:jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [jsonable(v) for v in value]
    return value


def analyze(path,block_size=16,batch=8):
    path=Path(path)
    with np.load(path/"samples.npz") as raw:
        weights=raw["weights"]
        saved_features=raw["features"]
        phase=raw["phase"]
        metadata=json.loads(str(raw["metadata_json"]))
        trace_data={key:raw[key] for key in ("kinetic","gamma","score_ward")}
    model=SU2Plane(Config(**metadata["config"]))
    model.features=saved_features
    model.b=_tensor(saved_features,model.config.device)
    out={"scope":"finite_regulator_sampling_and_current_defect_only",
         "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "raw_sha256":hashlib.sha256((path/"samples.npz").read_bytes()).hexdigest(),
         "block_size":block_size,"profiles":{},"traces":{}}
    stored={}
    for kind in ("broad","local"):
        values=profile(model,kind)
        chunks=[]
        flattened=weights.reshape(-1,*weights.shape[2:])
        for start in range(0,len(flattened),batch):
            chunks.append({k:v.cpu().numpy() for k,v in finite_haar_ward(
                model,_tensor(flattened[start:start+batch]),values).items()})
        arrays={key:np.concatenate([c[key] for c in chunks]).reshape(*phase.shape,*chunks[0][key].shape[1:]) for key in chunks[0]}
        estimates={key:reweight(arrays[key],phase,block_size,min_phase_snr=5) for key in
                   ("haar_ward_numerator","current_ward_numerator","ward_contact")}
        summary={key:{k:v for k,v in result.items() if k not in ("jackknife_replicas",)} for key,result in estimates.items()}
        summary["unweighted_rms_current_variation_defect"]=float(np.sqrt(arrays["current_defect_squared"].mean()/arrays["action_variation_squared"].mean()))
        out["profiles"][kind]=summary
        stored.update({kind+"_"+key:value for key,value in arrays.items()})
        for key in ("haar_ward_numerator","current_ward_numerator","ward_contact"):
            trace_data[kind+"_"+key]=arrays[key]
            trace_data[kind+"_"+key+"_weighted"]=arrays[key]*phase
    for key,trace in trace_data.items():
        for label,component in (("real",trace.real),("imag",trace.imag)) if np.iscomplexobj(trace) else (("real",trace),):
            out["traces"][key+"_"+label]={"autocorrelation":autocorrelation_ess(component),"split_rhat":split_rhat(component)}
    out["parameter_dilation"]=reweight(trace_data["score_ward"],phase,block_size,min_phase_snr=5)
    out["parameter_dilation"].pop("jackknife_replicas")
    np.savez_compressed(path/"ward_samples.npz",**stored)
    (path/"ward_summary.json").write_text(json.dumps(jsonable(out),indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--block-size",type=int,default=16)
    args=parser.parse_args()
    torch.set_num_threads(1)
    result=analyze(args.path,args.block_size)
    print(json.dumps(jsonable(result),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
