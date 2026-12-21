"""Action-derived Stein variance reduction for direct SU(2) NN observables.

No continuum correlator is used. The Gaussian auxiliary moments come from
the finite network's quadratic action. Their subtraction is completed by
the FULL interacting complex score, making a zero-mean integration-by-parts
control. Omitting that score correction would give the wrong ensemble.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from direct_wzw_su2 import Config, SU2Plane, _tensor
from direct_wzw_su2_ward import jsonable
from direct_wzw_metric_control import metric_protocol, probe_face_weights
from direct_wzw_planar_control import probe_pairs, pole_fit
from direct_wzw_statistics import reweight, autocorrelation_ess, split_rhat


class MetricStein:
    """Low-rank quadratic forms for the actual smeared FE metric operator."""
    def __init__(self,model,points):
        if model.config.coordinates!="exp" or model.config.measure!="haar":
            raise ValueError("polynomial Stein flux justified here only for the bounded exp-Haar chart")
        self.level=model.config.level
        self.dim=3
        self.w=probe_face_weights(model.surface,points)
        grad=model.grad.cpu().numpy()
        derivative=(grad[...,0]-1j*grad[...,1])/2
        face_r=np.einsum("fv,fvm->fm",derivative,model.features[model.surface.faces])
        width=max(np.count_nonzero(row) for row in self.w)
        self.r=np.zeros((len(points),width,model.nfree),dtype=complex)
        for p,row in enumerate(self.w):
            ids=np.flatnonzero(row)
            self.r[p,:len(ids)]=np.sqrt(row[ids,None])*face_r[ids]
        self.trace=-self.level*self.dim*np.einsum("pkm,pkm->p",self.r,self.r)
        cross=np.einsum("pkm,plm->pkl",self.r[::2],self.r[1::2])
        self.pair_mean=self.trace[::2]*self.trace[1::2]+2*self.dim*self.level**2*np.einsum("pkl,pkl->p",cross,cross)
        self.connected_mean=self.pair_mean-self.trace[::2]*self.trace[1::2]

    def apply(self,weights):
        projected=np.einsum("pkm,...ma->...pka",self.r,weights,optimize=True)
        return -self.level*np.einsum("pkm,...pka->...pma",self.r,projected,optimize=True)

    def controls(self,weights,delta_score,full_stress):
        """Return corrected one-point and uncentered TT sample observables."""
        aq=self.apply(weights)
        ad=self.apply(delta_score)
        quadratic=np.einsum("...pma,...ma->...p",aq,weights)
        delta_a=np.einsum("...pma,...ma->...p",aq,delta_score)
        qa,qb=quadratic[...,::2],quadratic[...,1::2]
        da,db=delta_a[...,::2],delta_a[...,1::2]
        ta,tb=self.trace[::2],self.trace[1::2]
        mixed=(ad[...,::2,:,:]*aq[...,1::2,:,:]+ad[...,1::2,:,:]*aq[...,::2,:,:]).sum((-1,-2))
        delta_grad_f=-.5*((qb+tb)*da+(qa+ta)*db)-mixed
        raw=full_stress[...,::2]*full_stress[...,1::2]
        improved_raw=raw-qa*qb+self.pair_mean+delta_grad_f
        improved_one=full_stress-quadratic+self.trace-delta_a
        return dict(raw_pair=raw,raw_one=full_stress,
                    improved_pair=improved_raw,improved_one=improved_one,
                    gaussian_pair=qa*qb,gaussian_one=quadratic,
                    pair_control=qa*qb-self.pair_mean-delta_grad_f,
                    one_control=quadratic-self.trace+delta_a)


def complex_delta_score(model,weights):
    q=weights.detach().requires_grad_(True)
    result=model.quantities(q)
    real_grad,=torch.autograd.grad(result["potential"].sum(),q,retain_graph=True)
    phase_grad,=torch.autograd.grad(result["gamma"].sum(),q)
    return (real_grad+1j*model.config.level*phase_grad-q).detach()


def connected_from_observables(one,pair,phase,block_size):
    vector=np.concatenate((pair,one),axis=-1)
    result=reweight(vector,phase,block_size,min_phase_snr=5)
    count=pair.shape[-1]
    def connected(value):
        return value[...,:count]-value[...,count::2]*value[...,count+1::2]
    result["estimate"]=connected(result["estimate"])
    result["jackknife_replicas"]=connected(result["jackknife_replicas"])
    replicas=result["jackknife_replicas"]
    flat=np.concatenate((replicas.real,replicas.imag),axis=-1)
    delta=flat-flat.mean(axis=0)
    result["covariance"]=(len(flat)-1)/len(flat)*delta.T@delta
    return result


def fit_summary(z,result,mask):
    if not np.any(mask): return None
    fit=pole_fit(z[mask],result["estimate"][mask])
    replicas=np.array([pole_fit(z[mask],r[mask])["coefficient"] for r in result["jackknife_replicas"]])
    flat=np.stack((replicas.real,replicas.imag),axis=-1)
    delta=flat-flat.mean(axis=0)
    covariance=(len(flat)-1)/len(flat)*delta.T@delta
    fit.update(covariance=covariance,standard_error=np.sqrt(np.diag(covariance)),
               fit_method="fixed_unweighted_complex_pole_no_covariance_inversion",
               pair_count=int(mask.sum()),continuum_central_charge_validated=False)
    return fit


def analyze(path,block_sizes=(16,32),batch=4):
    path=Path(path)
    target=path/"stein_analysis"
    target.mkdir(exist_ok=True)
    with np.load(path/"samples.npz") as raw:
        weights,phase,stress=raw["weights"],raw["phase"],raw["stress"]
        features=raw["features"]
        metadata=json.loads(str(raw["metadata_json"]))
    model=SU2Plane(Config(**metadata["config"]))
    model.features=features
    model.b=_tensor(features,model.config.device)
    protocol=metric_protocol()
    # Keep the physical measurement points of the independently audited
    # Gaussian control. The known WZW coefficient is absent from this file.
    protocol.update(stage="interacting_pilot_Stein_repair",block_sizes=list(block_sizes),
                    score_correction="full_complex_action_including_WZ_and_Haar",
                    fit="fixed unweighted complex pole, no covariance inversion",
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    raw_sha256=hashlib.sha256((path/"samples.npz").read_bytes()).hexdigest())
    protocol_text=json.dumps(jsonable(protocol),sort_keys=True,indent=2)+"\n"
    if (target/"protocol.json").exists():
        if (target/"protocol.json").read_text(encoding="utf-8")!=protocol_text:
            raise FileExistsError("preserve analysis protocol; select an unused analysis directory")
    else:
        (target/"protocol.json").write_text(protocol_text,encoding="utf-8")
    points,z,groups,centres=probe_pairs(protocol)
    control=MetricStein(model,points)
    # The new SU2 kernels save stress in the global planar frame already.
    full_stress=stress@control.w.T
    flat_weights=weights.reshape(-1,*weights.shape[2:])
    flat_stress=full_stress.reshape(-1,full_stress.shape[-1])
    chunks=[]
    for start in range(0,len(flat_weights),batch):
        w=flat_weights[start:start+batch]
        delta=complex_delta_score(model,_tensor(w,model.config.device)).cpu().numpy()
        chunks.append(control.controls(w,delta,flat_stress[start:start+batch]))
    arrays={key:np.concatenate([c[key] for c in chunks]).reshape(*phase.shape,-1) for key in chunks[0]}
    h=model.config.length/model.config.n
    boundary=np.minimum(model.config.length/2-abs(points[::2]),model.config.length/2-abs(points[1::2])).min(axis=1)
    eligible=(abs(z)/h>=protocol["checks"]["minimum_separation_over_h"]) & (boundary/abs(z)>=protocol["checks"]["minimum_boundary_distance_over_separation"])
    summary=dict(scope="finite_interacting_NN_control_variates_not_WZW_certification",protocol_sha256=hashlib.sha256(protocol_text.encode()).hexdigest(),
                 config=metadata["config"],sample_count=phase.size,eligible_pairs=int(eligible.sum()),
                 exact_finite_gaussian_diagnostic=fit_summary(z,dict(estimate=control.connected_mean,jackknife_replicas=np.tile(control.connected_mean,(4,1))),eligible),
                 block_results={})
    for block in block_sizes:
        item={}
        for method in ("raw","improved"):
            result=connected_from_observables(arrays[method+"_one"],arrays[method+"_pair"],phase,block)
            item[method]={"fit_geometric_window":fit_summary(z,result,eligible),
                          "fit_all_pairs_diagnostic":fit_summary(z,result,np.ones(len(z),bool)),
                          "phase_mean":result["phase_mean"],"phase_snr":result["phase_snr"],
                          "phase_valid":result["valid"],"block_count":result["block_count"]}
            np.savez_compressed(target/f"{method}_block{block}.npz",z=z,points=points,groups=groups,eligible=eligible,
                                connected=result["estimate"],replicas=result["jackknife_replicas"],covariance=result["covariance"])
        summary["block_results"][str(block)]=item
    # The observable used in the fixed unweighted pole fit has a scalar trace,
    # so its own autocorrelation can be checked without a huge noisy matrix.
    summary["traces"]={}
    use=eligible if eligible.any() else np.ones(len(z),bool)
    basis=1/(2*z[use]**4)
    for method in ("raw","improved"):
        trace=np.einsum("csp,p->cs",arrays[method+"_pair"][...,use],basis.conj())/np.vdot(basis,basis)
        for name,value in (("real",(phase*trace).real),("imag",(phase*trace).imag)):
            summary["traces"][method+"_"+name]={"ess":autocorrelation_ess(value),"split_rhat":split_rhat(value)}
    np.savez_compressed(target/"observables.npz",**arrays,phase=phase,z=z,points=points,eligible=eligible,
                        gaussian_one_expectation=control.trace,gaussian_pair_expectation=control.pair_mean)
    (target/"summary.json").write_text(json.dumps(jsonable(summary),indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--block-sizes",type=int,nargs="+",default=[16,32])
    args=parser.parse_args()
    torch.set_num_threads(1)
    result=analyze(args.path,tuple(args.block_sizes))
    print(json.dumps(jsonable(result),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
