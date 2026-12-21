"""Differentiable direct SU(2) NN ensembles on an explicitly regulated plane.

Two field spaces: exp of interpolated algebra coordinates, and normalized
interpolation of node quaternions. The latter is exactly equivariant under
global SU(2)_L x SU(2)_R as a field interpolation. The fixed identity
boundary ensemble retains only boundary-preserving transformations. Node Haar is pulled back through a
square invertible coefficient map. No WZW correlator or quantum level shift
is used. All kernels default to CPU float64.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from direct_wzw_surfaces import plane_patch


def _tensor(value, device="cpu"):
    return torch.as_tensor(np.array(value, copy=True), dtype=torch.float64, device=device)


def _cos_sinc(r2):
    r = torch.sqrt(torch.clamp(r2, min=1e-24))
    small = r2 < 1e-6
    cosine = torch.where(small, 1-r2/2+r2*r2/24-r2**3/720, torch.cos(r))
    sinc = torch.where(small, 1-r2/6+r2*r2/120-r2**3/5040, torch.sin(r)/r)
    derivative = torch.where(small, -1/3+r2/30-r2*r2/840+r2**3/45360,
                             (r*torch.cos(r)-torch.sin(r))/r**3)
    return cosine, sinc, derivative


def output_quaternion(u, du=None, coordinates="exp"):
    """q0 I+i q.sigma, with optional directional derivative (...,D,4)."""
    r2 = (u*u).sum(-1)
    if coordinates == "exp":
        c, sinc, derivative = _cos_sinc(r2)
        q = torch.cat((c[..., None], sinc[..., None]*u), -1)
        if du is None:
            return q
        dot = (u[..., None, :]*du).sum(-1)
        dq0 = -sinc[..., None]*dot
        dqv = sinc[..., None, None]*du + derivative[..., None, None]*dot[..., None]*u[..., None, :]
    elif coordinates == "cayley":
        den = 1+r2
        q = torch.cat((((1-r2)/den)[..., None], 2*u/den[..., None]), -1)
        if du is None:
            return q
        dot = (u[..., None, :]*du).sum(-1)
        dq0 = -4*dot/den[..., None]**2
        dqv = 2*du/den[..., None, None]-4*u[..., None, :]*dot[..., None]/den[..., None, None]**2
    else:
        raise ValueError("coordinates must be exp or cayley")
    return q, torch.cat((dq0[..., None], dqv), -1)


def multiply(q, p):
    """Quaternion multiplication for q0 I+i q.sigma (minus vector cross)."""
    return torch.cat(((q[..., 0]*p[..., 0]-(q[..., 1:]*p[..., 1:]).sum(-1))[..., None],
                      q[..., :1]*p[..., 1:]+p[..., :1]*q[..., 1:]
                      -torch.linalg.cross(q[..., 1:], p[..., 1:])), -1)


def quaternion_matrix(q):
    a, x, y, z = q.unbind(-1)
    return torch.stack((torch.stack((a+1j*z, y+1j*x), -1),
                        torch.stack((-y+1j*x, a-1j*z), -1)), -2)


def currents_from_quaternion(q, dq):
    base = q[..., 0, None, None]*dq[..., 1:]-q[..., None, 1:]*dq[..., :1]
    cross = torch.linalg.cross(q[..., None, 1:].expand_as(dq[..., 1:]), dq[..., 1:])
    return base+cross, base-cross  # g^-1 dg and dg g^-1


def north_wz_density(q, dq):
    r"""Pullback of B_N on S3\{-I}; derived by radial S3 volume integration.

    B_N=(2r-sin(2r))/(4pi) Omega_2. Global transitions must be tracked if a
    field crosses the omitted point. Small distance to it is saved, not hidden.
    """
    v, dv = q[..., 1:], dq[..., 1:]
    s2 = (v*v).sum(-1)
    s = torch.sqrt(torch.clamp(s2, min=1e-24))
    angle = torch.atan2(s, q[..., 0])
    coefficient = (2*angle-torch.sin(2*angle))/(4*math.pi*s**3)
    series = (1/3+s2/10+3*s2*s2/56+5*s2**3/144)/math.pi
    coefficient = torch.where((s2 < 1e-6) & (q[..., 0] > 0), series, coefficient)
    triple = (v*torch.linalg.cross(dv[..., 0, :], dv[..., 1, :])).sum(-1)
    return coefficient*triple


@dataclass(frozen=True)
class Config:
    n: int = 8
    length: float = 8.0
    level: int = 8
    coordinates: str = "exp"
    interpolation: str = "quaternion"
    measure: str = "haar"
    kinetic_factor: float = 1.0
    triangle_order: int = 5
    device: str = "cpu"


class SU2Plane:
    """A complete nodal NN, represented in kinetic-whitened spectral weights.

    Boundary node values are the identity; this defines the finite-volume
    variational problem, not a claimed general conformal boundary theory.
    """
    def __init__(self, config=Config()):
        self.config = config
        if config.level < 1 or int(config.level) != config.level or config.n < 2:
            raise ValueError("positive integer level and n>=2 required")
        if config.coordinates not in ("exp", "cayley") or config.interpolation not in ("algebra", "quaternion"):
            raise ValueError("invalid coordinates/interpolation")
        if config.measure not in ("haar", "flat") or config.kinetic_factor <= 0:
            raise ValueError("measure haar/flat and positive kinetic_factor required")
        if config.coordinates == "cayley" and config.measure == "flat":
            raise ValueError("unbounded flat Cayley measure is not a normalized negative control")
        if config.triangle_order < 1:
            raise ValueError("positive triangle quadrature order required")
        self.surface = plane_patch(config.n, config.length)
        vertices = self.surface.vertices
        self.free = np.max(abs(vertices[:, :2]), axis=1) < config.length/2-1e-10
        self.nfree = int(self.free.sum())
        self.dimension = self.nfree*3
        self.stiffness = self.surface.stiffness[np.ix_(self.free, self.free)]
        values, vectors = np.linalg.eigh(self.stiffness)
        scale = math.sqrt((2 if config.coordinates == "exp" else .5)*math.pi/config.level)
        feature = np.zeros((len(vertices), self.nfree))
        feature[self.free] = vectors*(scale/np.sqrt(values))[None, :]
        self.features = feature
        self.b = _tensor(feature, config.device)
        self.faces = torch.as_tensor(self.surface.faces.copy(), dtype=torch.long, device=config.device)
        alpha = np.asarray(self.surface.metadata["frame_angles"])
        grad = self.surface.gradients
        gx = np.cos(alpha)[:, None]*grad[..., 0]-np.sin(alpha)[:, None]*grad[..., 1]
        gy = np.sin(alpha)[:, None]*grad[..., 0]+np.cos(alpha)[:, None]*grad[..., 1]
        self.grad = _tensor(np.stack((gx, gy), -1), config.device)
        self.area = _tensor(self.surface.areas, config.device)
        # Tensor Gauss rule on a Duffy-mapped triangle. Weights sum to one.
        nodes, weights = np.polynomial.legendre.leggauss(config.triangle_order)
        nodes, weights = (nodes+1)/2, weights/2
        self.bary = _tensor([[1-u, u*(1-v), u*v] for u in nodes for v in nodes], config.device)
        self.quad_weights = _tensor([2*u*wu*wv for u, wu in zip(nodes, weights)
                                    for wv in weights], config.device)

    def node_coordinates(self, weights):
        return torch.einsum("vm,...ma->...va", self.b, weights)

    def parameters_from_nodes(self, nodes):
        return np.linalg.solve(self.features[self.free], np.asarray(nodes)[self.free])

    def field_jet(self, weights, *, node_quaternions=None):
        """Return node fields, quadrature fields and exact spatial derivatives."""
        if node_quaternions is None:
            node_u = self.node_coordinates(weights)
            node_q = output_quaternion(node_u, coordinates=self.config.coordinates)
        else:
            node_q = node_quaternions
            node_u = None
        if self.config.interpolation == "quaternion":
            nodes = node_q[..., self.faces, :]
            raw = torch.einsum("qv,...fva->...fqa", self.bary, nodes)
            draw = torch.einsum("fvd,...fva->...fda", self.grad, nodes)
            draw = draw.unsqueeze(-3).expand(*raw.shape[:-1], 2, 4)
            norm = torch.linalg.vector_norm(raw, dim=-1)
            safe = norm  # singular zero-norm configurations have no defined field
            q = raw/safe[..., None]
            dot = (q[..., None, :]*draw).sum(-1)
            dq = (draw-q[..., None, :]*dot[..., None])/safe[..., None, None]
        else:
            if node_u is None:
                raise ValueError("node_quaternions override only supports quaternion interpolation")
            nodes = node_u[..., self.faces, :]
            u = torch.einsum("qv,...fva->...fqa", self.bary, nodes)
            du = torch.einsum("fvd,...fva->...fda", self.grad, nodes)
            du = du.unsqueeze(-3).expand(*u.shape[:-1], 2, 3)
            q, dq = output_quaternion(u, du, self.config.coordinates)
            norm = torch.ones_like(q[..., 0])
        return node_q, q, dq, norm

    def integrate(self, value):
        return torch.einsum("f,q,...fq->...", self.area, self.quad_weights, value)

    def log_measure(self, weights, force_haar=False):
        u = self.node_coordinates(weights)[..., self.free, :]
        r2 = (u*u).sum(-1)
        if self.config.coordinates == "exp":
            _, sinc, _ = _cos_sinc(r2)
            logj = 2*torch.log(abs(sinc))
            valid = torch.all(r2 < math.pi**2, dim=-1)
        else:
            logj = -3*torch.log1p(r2)
            valid = torch.ones(r2.shape[:-1], dtype=torch.bool, device=r2.device)
        if self.config.measure == "flat" and not force_haar:
            logj = torch.zeros_like(logj)
        return logj.sum(-1), valid

    def quantities(self, weights, *, observables=False, force_haar=False, node_quaternions=None):
        node_q, q, dq, norm = self.field_jet(weights, node_quaternions=node_quaternions)
        a, left = currents_from_quaternion(q, dq)
        kinetic = self.config.level/(4*math.pi)*self.integrate((a*a).sum((-1, -2)))
        gamma = self.integrate(north_wz_density(q, dq))
        logj, valid = self.log_measure(weights, force_haar=force_haar)
        potential = self.config.kinetic_factor*kinetic-logj
        valid = valid & (norm.amin((-1, -2)) > 0) & torch.isfinite(potential) & torch.isfinite(gamma)
        result = dict(potential=potential, kinetic=kinetic, gamma=gamma,
                      phase=torch.exp(-1j*self.config.level*gamma), log_measure=logj,
                      valid=valid, interpolation_min_norm=norm.amin((-1, -2)),
                      # These minima are over quadrature nodes, not certified whole faces.
                      south_pole_min_distance=torch.sqrt((q[..., 0]+1)**2+(q[..., 1:]**2).sum(-1)).amin((-1,-2)))
        if observables:
            az = (a[..., 0, :]-1j*a[..., 1, :])/2
            leftbar = (left[..., 0, :]+1j*left[..., 1, :])/2
            stress = -self.config.kinetic_factor*self.config.level*(az*az).sum(-1)
            # J^a=k Tr((sigma_a/2) g^-1 partial g)=i k a_z^a.
            current = 1j*self.config.level*az
            left_current = -1j*self.config.level*leftbar
            result.update(field=node_q,
                          stress=torch.einsum("q,...fq->...f", self.quad_weights.to(stress.dtype), stress),
                          current=torch.einsum("q,...fqa->...fa", self.quad_weights.to(current.dtype), current),
                          left_current=torch.einsum("q,...fqa->...fa", self.quad_weights.to(current.dtype), left_current))
        return result

    def gradient(self, weights):
        q = weights.detach().requires_grad_(True)
        _, field, derivative, norm = self.field_jet(q)
        # The round S3 metric is |dq|^2=|g^-1 dg|^2. This avoids building
        # both Maurer-Cartan currents in every positive-weight force call.
        kinetic=self.config.level/(4*math.pi)*self.integrate((derivative*derivative).sum((-1,-2)))
        logj,valid=self.log_measure(q)
        potential=self.config.kinetic_factor*kinetic-logj
        gradient,=torch.autograd.grad(potential.sum(),q)
        with torch.no_grad():
            gamma=self.integrate(north_wz_density(field,derivative))
            valid=valid & (norm.amin((-1,-2))>0) & torch.isfinite(potential) & torch.isfinite(gamma)
        return potential.detach(),gradient.detach(),valid.detach()

    def score_ward(self, weights, force_haar=True):
        """Exact finite parameter-dilation Ward probe, not a conformal claim."""
        q = weights.detach().requires_grad_(True)
        result = self.quantities(q, force_haar=force_haar)
        grad_u, = torch.autograd.grad(result["potential"].sum(), q, retain_graph=True)
        grad_wz, = torch.autograd.grad(result["gamma"].sum(), q)
        score = (q*(grad_u+1j*self.config.level*grad_wz)).sum((-1,-2))/self.dimension
        return score.detach()



def _checkpoint_sources():
    """Hash the sampler and geometric implementation used by a checkpoint."""
    return {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("direct_wzw_su2.py","direct_wzw_surfaces.py")}


def _write_hmc_checkpoint(path, metadata, arrays):
    """Atomically replace one complete checkpoint; preserve the last good file."""
    import os
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle,metadata_json=np.asarray(json.dumps(metadata,sort_keys=True)),**arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary,path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_hmc_checkpoint(path):
    with np.load(path,allow_pickle=False) as data:
        metadata=json.loads(str(data["metadata_json"]))
        arrays={key:data[key] for key in data.files if key!="metadata_json"}
    if metadata.get("schema")!=1:
        raise ValueError("unsupported HMC checkpoint schema")
    return metadata,arrays


def hmc(model, samples=256, warmup=256, trajectories_between=1, chains=4,
        leapfrog_steps=8, step_size=.15, seed=20260912, progress=None, *,
        checkpoint_path=None, checkpoint_every=128, resume=False, protocol=None):
    """Metropolis-corrected HMC with optional exact trajectory-boundary resume.

    A checkpoint stores network weights, not the large derived current arrays.
    On resume the retained observables are deterministically reconstructed.
    Restoring the saved features, force, adaptation window and per-chain RNG
    states preserves the same subsequent chain. Source/configuration/protocol
    mismatches are refused. No field/action kernel is changed by checkpointing.
    """
    if min(samples, warmup+1, trajectories_between, chains, leapfrog_steps) < 1 or step_size <= 0:
        raise ValueError("invalid sampler parameters")
    if isinstance(checkpoint_every,bool) or not isinstance(checkpoint_every,int) or checkpoint_every<1:
        raise ValueError("checkpoint_every must be a positive integer")
    if resume and checkpoint_path is None:
        raise ValueError("resume requires a checkpoint path")
    checkpoint_path=Path(checkpoint_path) if checkpoint_path is not None else None
    if checkpoint_path is not None and checkpoint_path.exists() and not resume:
        raise FileExistsError("checkpoint exists; resume it or use a new path")
    sampler=dict(samples=samples,warmup=warmup,trajectories_between=trajectories_between,
                 chains=chains,leapfrog_steps=leapfrog_steps,initial_step_size=step_size,seed=seed)
    runtime=dict(numpy=np.__version__,torch=torch.__version__,device=model.config.device,
                 torch_threads=torch.get_num_threads())
    sources=_checkpoint_sources() if checkpoint_path is not None else None
    if checkpoint_path is not None and protocol is not None and "checkpoint_sources" in protocol:
        if protocol["checkpoint_sources"]!=sources:
            raise ValueError("current source differs from the frozen checkpoint protocol")
    maximum_step=1.8/leapfrog_steps
    stored={key:[] for key in ("weights","kinetic","gamma","phase","log_measure","field","stress","current","left_current",
                               "interpolation_min_norm","south_pole_min_distance","score_ward","energy_error")}
    begun=time.perf_counter()
    elapsed_before=0.
    total=warmup+samples*trajectories_between

    def record(qvalue,energy_difference):
        with torch.no_grad():
            observation=model.quantities(qvalue,observables=True)
        observation["weights"]=qvalue
        observation["score_ward"]=model.score_ward(qvalue)
        observation["energy_error"]=energy_difference
        for key in stored:
            stored[key].append(observation[key].detach().cpu().numpy())

    if resume:
        saved,arrays=_read_hmc_checkpoint(checkpoint_path)
        for label,expected in (("config",asdict(model.config)),("sampler",sampler),
                               ("source_sha256",sources),("protocol",protocol),("runtime",runtime)):
            if saved.get(label)!=expected:
                raise ValueError(f"HMC checkpoint {label} mismatch")
        start_iteration=saved.get("next_iteration")
        if not isinstance(start_iteration,int) or not 0<=start_iteration<=total:
            raise ValueError("invalid checkpoint iteration")
        expected_count=max(0,(start_iteration-warmup)//trajectories_between)
        shapes={"q":(chains,model.nfree,3),"force":(chains,model.nfree,3),
                "energy":(chains,),"eps":(chains,1,1),"accepted":(chains,),"window":(chains,),
                "features":model.features.shape,"retained_weights":(expected_count,chains,model.nfree,3),
                "retained_energy_error":(expected_count,chains)}
        for key,shape in shapes.items():
            if key not in arrays or arrays[key].shape!=shape:
                raise ValueError(f"checkpoint {key} shape mismatch")
            # Rejected proposal energy errors can legitimately be infinite;
            # current chain states, forces and saved features must be finite.
            if key!="retained_energy_error" and not np.isfinite(arrays[key]).all():
                raise ValueError(f"checkpoint {key} is nonfinite")
        if len(saved["rng_states"])!=chains:
            raise ValueError("checkpoint RNG count mismatch")
        model.features=arrays["features"].copy()
        model.b=_tensor(model.features,model.config.device)
        rngs=[np.random.default_rng() for _ in range(chains)]
        for rng,state in zip(rngs,saved["rng_states"]):
            rng.bit_generator.state=state
        q,force,energy,eps=(_tensor(arrays[key],model.config.device) for key in ("q","force","energy","eps"))
        accepted,window=arrays["accepted"].copy(),arrays["window"].copy()
        elapsed_before=float(saved["elapsed_seconds"])
        # No random numbers are drawn by reconstruction. Retained weights and
        # proposal energy errors are restored in their original temporal order.
        for weights_value,error_value in zip(arrays["retained_weights"],arrays["retained_energy_error"]):
            record(_tensor(weights_value,model.config.device),_tensor(error_value,model.config.device))
    else:
        rngs=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(chains)]
        initial=np.stack([r.normal(scale=.15+.15*i/max(1,chains-1),size=(model.nfree,3)) for i,r in enumerate(rngs)])
        q=_tensor(initial,model.config.device)
        energy,force,valid=model.gradient(q)
        if not torch.all(valid):
            raise ArithmeticError("initial configuration outside the allowed cell")
        eps=_tensor(np.full((chains,1,1),min(step_size,maximum_step)),model.config.device)
        accepted=np.zeros(chains)
        window=np.zeros(chains)
        start_iteration=0

    def checkpoint(next_iteration):
        if checkpoint_path is None:
            return
        metadata=dict(schema=1,config=asdict(model.config),sampler=sampler,runtime=runtime,
                      source_sha256=sources,protocol=protocol,next_iteration=next_iteration,
                      rng_states=[rng.bit_generator.state for rng in rngs],
                      elapsed_seconds=elapsed_before+time.perf_counter()-begun)
        count=len(stored["weights"])
        arrays=dict(q=q.detach().cpu().numpy(),force=force.detach().cpu().numpy(),
                    energy=energy.detach().cpu().numpy(),eps=eps.detach().cpu().numpy(),
                    accepted=accepted,window=window,features=model.features,
                    retained_weights=np.stack(stored["weights"]) if count else np.empty((0,chains,model.nfree,3)),
                    retained_energy_error=np.stack(stored["energy_error"]) if count else np.empty((0,chains)))
        _write_hmc_checkpoint(checkpoint_path,metadata,arrays)

    if not resume:
        checkpoint(0)
    for iteration in range(start_iteration,total):
        p0=_tensor(np.stack([r.normal(size=(model.nfree,3)) for r in rngs]),model.config.device)
        candidate,momentum=q.clone(),p0-eps*force/2
        for step in range(leapfrog_steps):
            candidate=candidate+eps*momentum
            new_energy,new_force,new_valid=model.gradient(candidate)
            momentum=momentum-eps*new_force*(.5 if step==leapfrog_steps-1 else 1)
        difference=new_energy-energy+((momentum*momentum-p0*p0).sum((-1,-2)))/2
        uniforms=_tensor([r.random() for r in rngs],model.config.device)
        take=(torch.log(uniforms)<-difference)&new_valid&torch.isfinite(difference)
        mask=take[:,None,None]
        q=torch.where(mask,candidate,q).detach()
        force=torch.where(mask,new_force,force)
        energy=torch.where(take,new_energy,energy)
        accepted_np=take.cpu().numpy()
        if iteration<warmup:
            window+=accepted_np
            if (iteration+1)%32==0:
                eps*=_tensor(np.exp(np.clip(window/32-.8,-.25,.15))[:,None,None],model.config.device)
                eps.clamp_(max=maximum_step)
                window[:]=0
        else:
            accepted+=accepted_np
            if (iteration-warmup+1)%trajectories_between==0:
                record(q,difference)
        if checkpoint_path is not None and ((iteration+1)%checkpoint_every==0 or iteration+1==total):
            checkpoint(iteration+1)
        if progress and ((iteration+1)%128==0 or iteration+1==total):
            progress(iteration+1,total)
    result={key:np.stack(value,axis=1) for key,value in stored.items()}
    result["acceptance"]=accepted/(samples*trajectories_between)
    result["final_step_size"]=eps[:,0,0].cpu().numpy()
    result["metadata"]=dict(config=asdict(model.config),**sampler,
                            maximum_whitened_trajectory_length=1.8,
                            parameter_count=model.dimension,
                            elapsed_seconds=elapsed_before+time.perf_counter()-begun,
                            phase_omitted_from_proposal_only=True,
                            continuum_status="UNRESOLVED",ward_type="finite_parameter_dilation_not_conformal",
                            device=model.config.device,torch=torch.__version__,numpy=np.__version__,
                            resumed_from_checkpoint=bool(resume),checkpoint_schema=1 if checkpoint_path else None)
    return result

def save_run(path, model, result, protocol=None):
    out=Path(path)
    out.mkdir(parents=True,exist_ok=True)
    names=("direct_wzw_su2.py","direct_wzw_surfaces.py")
    if protocol is None:
        raise ValueError("a protocol frozen before sampling is required")
    result["metadata"]["protocol"]=protocol
    source_dir=out/"source"
    source_dir.mkdir(exist_ok=True)
    for name in names:
        target=source_dir/name
        if not target.exists():
            target.write_bytes(Path(__file__).with_name(name).read_bytes())
    result["metadata"]["source_sha256"]={name:hashlib.sha256((source_dir/name).read_bytes()).hexdigest() for name in names}
    expected=protocol.get("source_sha256")
    if expected and result["metadata"]["source_sha256"]["direct_wzw_su2.py"]!=expected:
        raise ValueError("entry source and archived source differ")
    np.savez_compressed(out/"samples.npz",**{key:value for key,value in result.items() if key!="metadata"},
                        features=model.features,vertices=model.surface.vertices,faces=model.surface.faces,
                        face_coords=model.surface.face_coords,
                        metadata_json=np.asarray(json.dumps(result["metadata"],sort_keys=True)))
    (out/"metadata.json").write_text(json.dumps(result["metadata"],indent=2)+"\n",encoding="utf-8")
    return out



def main():
    import sys
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    parser.add_argument("--n",type=int,default=8)
    parser.add_argument("--length",type=float,default=8.)
    parser.add_argument("--level",type=int,default=8)
    parser.add_argument("--coordinates",choices=("exp","cayley"),default="exp")
    parser.add_argument("--interpolation",choices=("algebra","quaternion"),default="quaternion")
    parser.add_argument("--measure",choices=("haar","flat"),default="haar")
    parser.add_argument("--kinetic-factor",type=float,default=1.)
    parser.add_argument("--triangle-order",type=int,default=5)
    parser.add_argument("--samples",type=int,default=256)
    parser.add_argument("--warmup",type=int,default=256)
    parser.add_argument("--thin",type=int,default=1)
    parser.add_argument("--chains",type=int,default=4)
    parser.add_argument("--leapfrog-steps",type=int,default=8)
    parser.add_argument("--step-size",type=float,default=.15)
    parser.add_argument("--seed",type=int,default=20260912)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--checkpoint-every",type=int,default=128,
                        help="write an atomic checkpoint after this many trajectories")
    parser.add_argument("--resume",action="store_true",
                        help="resume output/checkpoint.npz using the original frozen arguments")
    args=parser.parse_args()
    torch.set_num_threads(1)
    out=Path(args.output)
    checkpoint_path=out/"checkpoint.npz"
    if args.resume:
        if (out/"samples.npz").exists():
            raise FileExistsError("the run already has final samples; preserve completed evidence")
        if not checkpoint_path.exists() or not (out/"protocol.json").exists():
            raise FileNotFoundError("resume requires the original protocol.json and checkpoint.npz")
        protocol_bytes=(out/"protocol.json").read_bytes()
        protocol=json.loads(protocol_bytes)
        if protocol.get("checkpoint_schema")!=1:
            raise ValueError("this run has no supported checkpoint protocol")
        supplied={item.split("=",1)[0] for item in sys.argv[1:] if item.startswith("--")}
        saved_arguments=protocol["arguments"]
        # Unspecified options are restored, while explicitly changed sampling
        # or model options are errors. --output and --resume are operational.
        for key in vars(args):
            if key in ("output","resume"):
                continue
            option="--"+key.replace("_","-")
            if key not in saved_arguments:
                raise ValueError(f"original protocol is missing {key}")
            if option in supplied and getattr(args,key)!=saved_arguments[key]:
                raise ValueError(f"resume argument {option} differs from the frozen protocol")
            setattr(args,key,saved_arguments[key])
        if protocol.get("checkpoint_sources")!=_checkpoint_sources():
            raise ValueError("resume source differs from the frozen protocol; use its archived source")
        for name,digest in protocol["checkpoint_sources"].items():
            archived=out/"source"/name
            if not archived.exists() or hashlib.sha256(archived.read_bytes()).hexdigest()!=digest:
                raise ValueError(f"archived source mismatch: {name}")
        protocol_digest=hashlib.sha256(protocol_bytes).hexdigest()
    else:
        out.mkdir(parents=True,exist_ok=True)
        if any((out/name).exists() for name in ("samples.npz","protocol.json","checkpoint.npz")):
            raise FileExistsError("choose a new output directory; preserve frozen evidence")
        protocol=dict(version=2,checkpoint_schema=1,stage="exploratory_regulated_SU2",
                      arguments=vars(args),exact_WZW_inputs=False,
                      protocol_digest_convention="utf8_lf",
                      normalization="action_metric_and_charge_variation",
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      checkpoint_sources=_checkpoint_sources(),
                      purpose="sampler_and_regulator_diagnosis_not_central_charge_validation")
        protocol_text=json.dumps(protocol,sort_keys=True,indent=2)+"\n"
        (out/"protocol.json").write_bytes(protocol_text.encode("utf-8"))
        protocol_digest=hashlib.sha256(protocol_text.encode()).hexdigest()
        (out/"source").mkdir(exist_ok=True)
        for name in protocol["checkpoint_sources"]:
            (out/"source"/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    config=Config(**{key:getattr(args,key) for key in Config.__dataclass_fields__})
    model=SU2Plane(config)
    frozen_protocol=dict(sha256=protocol_digest,**protocol)
    result=hmc(model,samples=args.samples,warmup=args.warmup,trajectories_between=args.thin,
               chains=args.chains,leapfrog_steps=args.leapfrog_steps,step_size=args.step_size,
               seed=args.seed,progress=lambda i,n: print(f"trajectory {i}/{n}",flush=True),
               checkpoint_path=checkpoint_path,checkpoint_every=args.checkpoint_every,
               resume=args.resume,protocol=frozen_protocol)
    save_run(args.output,model,result,frozen_protocol)
    print(json.dumps(dict(acceptance=result["acceptance"].tolist(),
                          seconds=result["metadata"]["elapsed_seconds"])),flush=True)


if __name__=="__main__":
    main()
