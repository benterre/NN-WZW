"""A finite-action family exposing the fixed north-potential quadrature pole.

This deterministic diagnostic is not a measurement of rare-region probability.
The literal production floor is distinguished from the uncapped local formula.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
import torch

from direct_wzw_su2 import Config,SU2Plane,_tensor,north_wz_density


def selected_geometry(model):
    faces=model.surface.faces
    index=int(np.flatnonzero(model.free[faces].all(axis=1))[0])
    rule=model.bary.cpu().numpy()
    iq=int(np.argmin(((rule-1/3)**2).sum(-1)))
    lam=rule[iq]
    amplitude=.3*lam[2]/max(lam)
    base=np.array([[amplitude,0,0],[0,amplitude,0],
                   [-amplitude*lam[0]/lam[2],-amplitude*lam[1]/lam[2],0.]])
    return index,iq,faces[index].copy(),base


def family(model,offset):
    """Three south nodes with a common vector offset; other nodes are identity."""
    _,_,ids,base=selected_geometry(model)
    offset=torch.as_tensor(offset,dtype=torch.float64,device=model.config.device)
    if offset.shape!=(3,) or not torch.isfinite(offset).all():
        raise ValueError('finite three-component offset required')
    v=_tensor(base,model.config.device)+offset
    if torch.any((v*v).sum(-1)>=1):raise ValueError('south-node vectors leave unit ball')
    lower=torch.cat((-torch.sqrt(1-(v*v).sum(-1))[:,None],v),-1)
    nodes=torch.zeros((len(model.free),4),dtype=torch.float64,device=model.config.device)
    nodes[:,0]=1
    return nodes.index_put((torch.tensor(ids.copy(),device=model.config.device),),lower)


def convex_face_minimum(nodes,faces):
    """Minimize |sum lambda_i q_i| on each closed triangle.

    Vertices, edge stationary points and the affine-plane stationary point
    exhaust the minimum. Rank-deficient interior minima also meet an edge.
    """
    nodes=np.asarray(nodes,dtype=float)
    if not np.isfinite(nodes).all():raise ValueError('finite nodes required')
    minima=[]
    for q in nodes[np.asarray(faces)]:
        candidates=[float(v@v) for v in q]
        for i,j in ((0,1),(0,2),(1,2)):
            d=q[j]-q[i];den=d@d
            t=np.clip(-(q[i]@d)/den,0,1) if den else 0.
            v=q[i]+t*d;candidates.append(float(v@v))
        matrix=np.stack((q[1]-q[0],q[2]-q[0]),-1)
        a=np.linalg.lstsq(matrix,-q[0],rcond=None)[0]
        if a.min()>=0 and a.sum()<=1:
            v=q[0]+matrix@a;candidates.append(float(v@v))
        minima.append(math.sqrt(max(min(candidates),0.)))
    return np.array(minima)


def independent_gamma(model,nodes):
    """NumPy normalization and uncapped north coefficient, away from its pole."""
    local=np.asarray(nodes)[model.surface.faces]
    raw=np.einsum('qi,fia->fqa',model.bary.cpu().numpy(),local)
    draw=np.einsum('fid,fia->fda',model.grad.cpu().numpy(),local)[:,None]
    norm=np.linalg.norm(raw,axis=-1)
    q=raw/norm[...,None]
    dq=(draw-q[...,None,:]*(q[...,None,:]*draw).sum(-1)[...,None])/norm[...,None,None]
    v=q[...,1:];s=np.linalg.norm(v,axis=-1)
    if np.any((s<1e-14)&(q[...,0]<0)):raise ValueError('uncapped formula meets south pole')
    coefficient=(1/3+s*s/10+3*s**4/56+5*s**6/144)/np.pi
    mask=s>=1e-3
    coefficient[mask]=(2*np.arctan2(s[mask],q[...,0][mask])-2*s[mask]*q[...,0][mask])/(4*np.pi*s[mask]**3)
    south=(s<1e-3)&(q[...,0]<0)
    coefficient[south]=1/(2*s[south]**3)-coefficient[south]
    triple=(v*np.cross(dq[...,0,1:],dq[...,1,1:])).sum(-1)
    return float(np.einsum('f,q,fq->',model.area.cpu().numpy(),model.quad_weights.cpu().numpy(),coefficient*triple))


def evaluate(model,epsilon):
    eps=torch.tensor(epsilon,dtype=torch.float64,requires_grad=True)
    offset=torch.stack((eps*0,eps*0,eps))
    nodes=family(model,offset)
    dummy=torch.zeros((model.nfree,3),dtype=torch.float64)
    _,q,dq,norm=model.field_jet(dummy,node_quaternions=nodes)
    gamma=model.integrate(north_wz_density(q,dq))
    derivative,=torch.autograd.grad(gamma,eps)
    kinetic=model.config.level/(4*np.pi)*model.integrate((dq*dq).sum((-1,-2)))
    node_array=nodes.detach().numpy();radius=np.linalg.norm(node_array[:,1:],axis=-1)
    angle=np.arctan2(radius,node_array[:,0]);factor=np.ones_like(radius)
    np.divide(angle,radius,out=factor,where=radius>0)
    node_u=node_array[:,1:]*factor[:,None]
    weights=model.parameters_from_nodes(node_u)
    reconstructed=model.field_jet(_tensor(weights))[0].detach().numpy()
    face,iq,_,_=selected_geometry(model)
    result={'epsilon':epsilon,'gamma_capped':float(gamma.detach()),
            'gamma_derivative_capped':float(derivative),'epsilon_squared_gamma':float(epsilon**2*gamma.detach()),
            'epsilon_cubed_derivative':float(epsilon**3*derivative),
            'kinetic':float(kinetic.detach()),'log_haar':float(2*np.log(np.sinc(angle/np.pi)).sum()),
            'whole_face_minimum_norm':float(convex_face_minimum(node_array,model.surface.faces).min()),
            'quadrature_minimum_norm':float(norm.min().detach()),
            'selected_distance_to_south':float(torch.linalg.vector_norm(q[face,iq]-_tensor([-1.,0,0,0])).detach()),
            'nn_nodal_reconstruction_error':float(abs(reconstructed-node_array).max())}
    if not np.isfinite(list(result.values())).all():raise ValueError('nonfinite family diagnostic')
    if epsilon>=1e-6:
        result['independent_uncapped_gamma']=independent_gamma(model,node_array)
        result['independent_relative_error']=abs(result['independent_uncapped_gamma']-result['gamma_capped'])/abs(result['gamma_capped'])
    return result,node_array,weights


def run(output):
    output=Path(output)
    if output.exists():raise FileExistsError('preserve existing pole audit')
    output.mkdir(parents=True);source=output/'source';source.mkdir()
    names=(Path(__file__).name,'direct_wzw_su2.py','direct_wzw_surfaces.py')
    hashes={}
    for name in names:
        data=Path(__file__).with_name(name).read_bytes();(source/name).write_bytes(data)
        hashes[name]=hashlib.sha256(data).hexdigest()
    protocol={'scope':'deterministic finite-action accessibility and fixed-potential quadrature singularity; no rare-region probability estimate',
              'config':{'n':4,'length':4.,'level':32,'triangle_order':5,'interpolation':'quaternion'},
              'selection':'first all-interior face, quadrature barycentric coordinates nearest the centroid',
              'epsilon_values':[.03,.01,.003,.001,.0003,.0001,1e-5,1e-6,1e-11,1e-12,1e-13,1e-14],
              'literal_s_floor':1e-12,
              'protocol_amendment':'v1 used an arbitrary norm>0.05 guard and failed at0.04425; v2 replaces it with the derived positive Lipschitz lower bound, preserving v1',
              'source_hashes':hashes,'source_capture':'before model construction and numerical evaluation',
              'checks':{'independent_gamma_relative_error':1e-10,'nn_reconstruction_error':1e-12,
                        'asymptotic_relative_error_at_epsilon_1e_6':1e-6,
                        'whole_face_norm_certificate':'minimum at zero minus maximum node displacement over0<=epsilon<=0.03'},
              'interpretation':'uncapped generic score has nonabsolute first and infinite second moments; the literal cap cuts off this argument but has no demonstrated floor-independent limit',
              'runtime':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__}}
    encoded=(json.dumps(protocol,indent=2,sort_keys=True)+'\n').encode()
    (output/'protocol.json').write_bytes(encoded)
    model=SU2Plane(Config(**protocol['config']));face,iq,ids,base=selected_geometry(model)
    at_zero=family(model,[0.,0.,0.]).numpy()
    raw_derivative=np.einsum('id,ia->da',model.grad.numpy()[face],at_zero[ids,1:])
    leading=float(model.area[face]*model.quad_weights[iq]*np.cross(raw_derivative[0],raw_derivative[1])[2]/2)
    scalar=float(model.bary[iq].numpy()@at_zero[ids,0])
    minimum_zero=float(convex_face_minimum(at_zero,model.surface.faces).min())
    maximum_offset=max(protocol['epsilon_values'])
    extreme=family(model,[0.,0.,maximum_offset]).numpy()
    maximum_displacement=float(np.linalg.norm(extreme-at_zero,axis=-1).max())
    certified_lower=minimum_zero-maximum_displacement
    selection={'whole_face_minimum_at_zero':minimum_zero,
               'maximum_node_displacement':maximum_displacement,
               'uniform_raw_norm_lower_bound':certified_lower,'face':face,'quadrature':iq,'node_indices':ids.tolist(),'barycentric':model.bary[iq].tolist(),
               'south_vectors_at_zero':base.tolist(),'leading_gamma_coefficient':leading,
               'target_offset_jacobian':(np.eye(3)/abs(scalar)).tolist()}
    (output/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
    rows=[];nodes=[];weights=[]
    for epsilon in protocol['epsilon_values']:
        row,q,w=evaluate(model,epsilon);rows.append(row);nodes.append(q);weights.append(w)
    reference=rows[7]
    checks={'independent_gamma':max(r.get('independent_relative_error',0) for r in rows)<1e-10,
            'nn_reconstruction':max(r['nn_nodal_reconstruction_error'] for r in rows)<1e-12,
            'positive_whole_face_norm':certified_lower>0 and min(r['whole_face_minimum_norm'] for r in rows)>=certified_lower-1e-12,
            'gamma_power':abs(reference['epsilon_squared_gamma']/leading-1)<1e-6,
            'score_power':abs(reference['epsilon_cubed_derivative']/(-2*leading)-1)<1e-6,
            'literal_cap_turnover':rows[-1]['gamma_derivative_capped']>0 and rows[7]['gamma_derivative_capped']<0}
    np.savez_compressed(output/'family.npz',nodes=np.array(nodes),weights=np.array(weights),features=model.features,
                         epsilon=np.array(protocol['epsilon_values']),nodes_at_zero=at_zero)
    summary={'protocol_sha256':hashlib.sha256(encoded).hexdigest(),'scope':protocol['scope'],
             'selection':selection,'rows':rows,'checks':checks,'all_checks_pass':all(checks.values()),
             'formal_scope':'No assertion of strictly infinite moments for the literal finite-floor kernel or of observed-sample bias.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output');args=parser.parse_args()
    torch.set_num_threads(1);print(json.dumps(run(args.output),indent=2))
