"""Bounded direct SU(2) interpolation benchmark on matched physical fields.

Two genuinely different NN field spaces share the same nodal matrix values:
exponentiation of affine algebra features, and normalized affine quaternion
features. This deterministic architecture diagnostic contains no Monte Carlo
ensemble or CFT benchmark. NumPy kernels run on CPU without accelerator probes.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

SIGMA=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])


def encode(value):
    if isinstance(value,np.ndarray): return encode(value.tolist())
    if isinstance(value,np.generic): return encode(value.item())
    if isinstance(value,complex): return {"real":value.real,"imag":value.imag}
    if isinstance(value,dict): return {str(k):encode(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [encode(v) for v in value]
    return value


def write_json(path,value):
    Path(path).write_text(json.dumps(encode(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')


def matrix(q):
    return q[...,0,None,None]*np.eye(2)+1j*np.einsum('...a,aij->...ij',q[...,1:],SIGMA)


def quaternion(g):
    return np.concatenate((np.trace(g,axis1=-2,axis2=-1).real[...,None]/2,
                           np.einsum('aij,...ji->...a',-1j*SIGMA,g).real/2),axis=-1)


def exp_jet(u,du=None):
    r2=np.sum(u*u,axis=-1); r=np.sqrt(r2); sinc=np.sinc(r/np.pi)
    q=np.concatenate((np.cos(r)[...,None],sinc[...,None]*u),axis=-1)
    if du is None: return q
    coefficient=np.empty_like(r)
    small=r2<1e-8
    coefficient[small]=-1/3+r2[small]/30-r2[small]**2/840
    coefficient[~small]=(np.cos(r[~small])-sinc[~small])/r2[~small]
    dot=np.sum(u[...,None,:]*du,axis=-1)
    dq0=-sinc[...,None]*dot
    dqv=sinc[...,None,None]*du+coefficient[...,None,None]*dot[...,None]*u[...,None,:]
    return q,np.concatenate((dq0[...,None],dqv),axis=-1)


def principal_log(q):
    radius=np.linalg.norm(q[...,1:],axis=-1)
    angle=np.arctan2(radius,q[...,0]); factor=np.ones_like(angle)
    valid=radius>1e-12; factor[valid]=angle[valid]/radius[valid]
    if np.any((~valid)&(q[...,0]<0)): raise ValueError('principal log at omitted south pole')
    return factor[...,None]*q[...,1:]



def independent_node_matrices(node_u):
    """Scalar Pauli exponential, independent of exp_jet and matrix helpers."""
    result=np.empty((len(node_u),2,2),dtype=complex)
    for index,(a,b,c) in enumerate(node_u):
        radius=float(np.sqrt(a*a+b*b+c*c))
        factor=np.sin(radius)/radius if radius else 1.
        cosine=np.cos(radius)
        result[index]=[[cosine+1j*factor*c,factor*b+1j*factor*a],
                       [-factor*b+1j*factor*a,cosine-1j*factor*c]]
    return result


def nodal_interpolation_check(mesh,node_u):
    """Evaluate both finite fields at every triangle vertex against exact g_i."""
    vertex_mesh={**mesh,'bary':np.eye(3)}
    exact=independent_node_matrices(node_u)[mesh['faces']]
    fields={name:matrix(interpolate(vertex_mesh,node_u,name)[0])
            for name in ('algebra_exp','normalized_quaternion')}
    return {'each_field_against_independent_node_matrices':{
                name:float(np.max(abs(value-exact))) for name,value in fields.items()},
            'between_representations':float(np.max(abs(fields['algebra_exp']-fields['normalized_quaternion'])))}

def smooth_coordinates(points,length=8.,amplitude=.45):
    x,y=np.moveaxis(np.asarray(points),-1,0)
    a=np.pi/length; b=2*a
    e=np.cos(a*x)*np.cos(a*y)
    ex=-a*np.sin(a*x)*np.cos(a*y); ey=-a*np.cos(a*x)*np.sin(a*y)
    v=np.stack((np.sin(b*x),np.sin(b*y),.7+.2*np.cos(b*(x+y))),axis=-1)
    vx=np.stack((b*np.cos(b*x),np.zeros_like(x),-.2*b*np.sin(b*(x+y))),axis=-1)
    vy=np.stack((np.zeros_like(x),b*np.cos(b*y),-.2*b*np.sin(b*(x+y))),axis=-1)
    u=amplitude*e[...,None]*v
    ux=amplitude*(ex[...,None]*v+e[...,None]*vx)
    uy=amplitude*(ey[...,None]*v+e[...,None]*vy)
    return u,np.stack((ux,uy),axis=-2)


def geometry(n,length,order):
    vertices=np.array([(length*(i/n-.5),length*(j/n-.5)) for j in range(n+1) for i in range(n+1)])
    faces=[]
    for j in range(n):
        for i in range(n):
            a=j*(n+1)+i; b=a+1; d=a+n+1; c=d+1
            faces.extend(((a,b,c),(a,c,d)))
    faces=np.array(faces)
    xy=vertices[faces]
    gradients=np.array([np.linalg.inv(np.column_stack((np.ones(3),tri)))[1:].T for tri in xy])
    areas=np.array([abs(np.linalg.det(np.column_stack((tri[1]-tri[0],tri[2]-tri[0]))))/2 for tri in xy])
    x,w=np.polynomial.legendre.leggauss(order); x=(x+1)/2; w=w/2
    bary=np.array([[1-u,u*(1-v),u*v] for u in x for v in x])
    quadrature=np.array([2*u*wu*wv for u,wu in zip(x,w) for wv in w])
    points=np.einsum('qv,fva->fqa',bary,xy)
    return {'vertices':vertices,'faces':faces,'gradients':gradients,'areas':areas,
            'bary':bary,'quadrature':quadrature,'points':points,
            'weights':areas[:,None]*quadrature[None,:]}


def interpolate(mesh,node_u,representation):
    faces=mesh['faces']; bary=mesh['bary']; grad=mesh['gradients']
    if representation=='algebra_exp':
        nodal=node_u[faces]
        u=np.einsum('qv,fva->fqa',bary,nodal)
        du=np.broadcast_to(np.einsum('fvd,fva->fda',grad,nodal)[:,None,:,:],u.shape[:-1]+(2,3))
        return exp_jet(u,du)
    if representation=='normalized_quaternion':
        return interpolate_quaternions(mesh,exp_jet(node_u))
    raise ValueError('unsupported representation')


def interpolate_quaternions(mesh,node_q):
    nodal=node_q[mesh['faces']]
    raw=np.einsum('qv,fva->fqa',mesh['bary'],nodal)
    draw=np.einsum('fvd,fva->fda',mesh['gradients'],nodal)[:,None,:,:]
    norm=np.linalg.norm(raw,axis=-1)
    if norm.min()<=0: raise ArithmeticError('undefined normalized quaternion interpolation')
    q=raw/norm[...,None]
    dq=(draw-q[...,None,:]*np.sum(q[...,None,:]*draw,axis=-1)[...,None])/norm[...,None,None]
    return q,dq


def observables(q,dq,weights,level):
    g=matrix(q); dg=matrix(dq)
    maurer=np.swapaxes(g.conj(),-1,-2)[...,None,:,:]@dg
    trace=np.einsum('...dij,...dji->...',maurer,maurer).real
    kinetic=-level/(8*np.pi)*np.sum(weights*trace)
    v=q[...,1:]; s2=np.sum(v*v,axis=-1); s=np.sqrt(s2)
    angle=np.arctan2(s,q[...,0]); coefficient=np.zeros_like(s)
    regular=s>1e-3
    coefficient[regular]=(2*angle[regular]-np.sin(2*angle[regular]))/(4*np.pi*s[regular]**3)
    small=(~regular)&(q[...,0]>0)
    coefficient[small]=(1/3+s2[small]/10+3*s2[small]**2/56+5*s2[small]**3/144)/np.pi
    if np.any((~regular)&(~small)): raise ArithmeticError('north WZ chart unavailable')
    local_wz=coefficient*np.sum(v*np.cross(dq[...,0,1:],dq[...,1,1:]),axis=-1)
    gamma=np.sum(weights*local_wz)
    return {'kinetic':float(kinetic),'gamma':float(gamma),'complex_action':kinetic+1j*level*gamma,
            'wz_density_max_abs':float(np.max(abs(local_wz))),
            'wz_density_l1':float(np.sum(weights*abs(local_wz))),
            'unitarity_max_error':float(np.max(abs(np.swapaxes(g.conj(),-1,-2)@g-np.eye(2)))),
            'local_wz':local_wz}


def error_norms(q,dq,reference_q,reference_dq,weights):
    g,dg=matrix(q),matrix(dq); ref,dref=matrix(reference_q),matrix(reference_dq)
    field_squared=np.sum(abs(g-ref)**2,axis=(-1,-2))
    derivative_squared=np.sum(abs(dg-dref)**2,axis=(-1,-2,-3))
    l2=float(np.sqrt(np.sum(weights*field_squared)))
    h1=float(np.sqrt(np.sum(weights*derivative_squared)))
    return {'matrix_L2_error':l2,'matrix_L2_relative_error':l2/np.sqrt(np.sum(weights*np.sum(abs(ref)**2,axis=(-1,-2)))),
            'matrix_H1_seminorm_error':h1,'matrix_H1_relative_error':h1/np.sqrt(np.sum(weights*np.sum(abs(dref)**2,axis=(-1,-2,-3))))}


def reference_integral(order,length,amplitude,level):
    x,w=np.polynomial.legendre.leggauss(order)
    grid=np.array([(length*u/2,length*v/2) for u in x for v in x])
    weights=(length/2)**2*np.outer(w,w).ravel()
    u,du=smooth_coordinates(grid,length,amplitude); q,dq=exp_jet(u,du)
    result=observables(q,dq,weights,level)
    result.pop('local_wz')
    return result


def independent_reference_derivative_check(length,amplitude):
    points=np.array([[-1.3,.4],[.6,-.8],[1.5,1.1]])
    u,du=smooth_coordinates(points,length,amplitude); q,dq=exp_jet(u,du)
    error=[]; eps=1e-5
    for direction in range(2):
        shift=np.zeros(2); shift[direction]=eps
        up,_=smooth_coordinates(points+shift,length,amplitude)
        um,_=smooth_coordinates(points-shift,length,amplitude)
        finite=(matrix(exp_jet(up))-matrix(exp_jet(um)))/(2*eps)
        error.append(np.max(abs(finite-matrix(dq[:,direction]))))
    return {'matrix_derivative_max_error':float(max(error)),'finite_difference_step':eps,'points':points}


def equivariance_check(mesh,seed):
    rng=np.random.default_rng(seed)
    nodes=rng.normal(scale=.25,size=(len(mesh['vertices']),3))
    qnodes=exp_jet(nodes)
    rotations={'left':(matrix(exp_jet(np.array([.35,-.20,.12]))),np.eye(2)),
               'right':(np.eye(2),matrix(exp_jet(np.array([-.10,.28,.20]))))}
    results={}
    for representation in ('algebra_exp','normalized_quaternion'):
        q,dq=interpolate(mesh,nodes,representation)
        field=matrix(q); derivative=matrix(dq); rows={}
        for name,(left,right) in rotations.items():
            transformed_nodes=quaternion(left@matrix(qnodes)@right)
            if representation=='algebra_exp': actual_q,actual_dq=interpolate(mesh,principal_log(transformed_nodes),representation)
            else: actual_q,actual_dq=interpolate_quaternions(mesh,transformed_nodes)
            rows[name]={'matrix_field_max_error':float(np.max(abs(matrix(actual_q)-left@field@right))),
                        'matrix_derivative_max_error':float(np.max(abs(matrix(actual_dq)-left@derivative@right)))}
        results[representation]=rows
    raw=np.einsum('qv,fva->fqa',mesh['bary'],qnodes[mesh['faces']])
    return {'scope':'Interpolation-level test on all nodes; no fixed-boundary ensemble symmetry is asserted.',
            'seed':seed,'nodal_coordinates':nodes,'minimum_interpolated_quaternion_norm':float(np.min(np.linalg.norm(raw,axis=-1))),
            'minimum_original_node_scalar_component':float(np.min(qnodes[:,0])),'results':results}


def affine_commuting_check(mesh,level,slope):
    xy=mesh['vertices']; node_u=np.zeros((len(xy),3)); node_u[:,2]=slope*(xy[:,0]+2*xy[:,1]+.3)
    points=mesh['points']; theta=slope*(points[...,0]+2*points[...,1]+.3)
    direct=np.zeros(theta.shape+(2,2),complex)
    direct[...,0,0]=np.exp(1j*theta); direct[...,1,1]=np.exp(-1j*theta)
    derivative=np.stack((1j*slope*SIGMA[2]@direct,2j*slope*SIGMA[2]@direct),axis=-3)
    exact_kinetic=5*level*slope**2*np.sum(mesh['weights'])/(4*np.pi)
    rows={}
    for representation in ('algebra_exp','normalized_quaternion'):
        q,dq=interpolate(mesh,node_u,representation)
        obs=observables(q,dq,mesh['weights'],level)
        rows[representation]={'field_max_error':float(np.max(abs(matrix(q)-direct))),
                              'derivative_max_error':float(np.max(abs(matrix(dq)-derivative))),
                              'kinetic_error':float(abs(obs['kinetic']-exact_kinetic)),
                              'gamma':obs['gamma']}
    return {'scope':'Independent diagonal matrix formula for an affine commuting algebra field; an exact case only for algebra interpolation.',
            'slope':slope,'exact_kinetic':float(exact_kinetic),'results':rows}


def protocol():
    return {'schema':2,'group':'SU(2), simply connected','level':8,'length':8.,'meshes':[8,16,32],
            'triangle_quadrature_order':5,'reference_tensor_gauss_orders':[64,96],'smooth_amplitude':.45,
            'smooth_algebra_coordinates':'u=.45*cos(pi*x/L)*cos(pi*y/L)*(sin(2*pi*x/L),sin(2*pi*y/L),.7+.2*cos(2*pi*(x+y)/L))',
            'representations':['algebra_exp','normalized_quaternion'],
            'matching':'identical physical nodal SU2 matrices; same hidden piecewise affine features and triangle quadrature',
            'error_norms':'matrix Frobenius L2 and full two-direction H1 seminorm; absolute and reference-normalized',
            'timing_repeats':7,'timing_scope':'node-to-field and spatial-jet evaluation only; includes node exponentials where needed; excludes geometry, reference integration and observables',
            'equivariance_mesh':8,'equivariance_seed':818237,'affine_commuting_slope':.07,
            'checks':{'reference_action_absolute_change':1e-10,'reference_derivative_max_error':1e-8,
                      'minimum_wz_density_l1':1e-6,'normalized_equivariance_max_error':1e-12,
                      'affine_exponential_max_error':1e-12,'nodal_matrix_max_error':1e-12,
                      'strictly_decreasing_L2_H1':True},
            'scope':'Deterministic representation/accuracy benchmark, no sampled ensemble, current algebra, central charge or duality result.'}


def run(output):
    output=Path(output)
    if output.exists() and any(output.iterdir()): raise FileExistsError('use a new output directory')
    output.mkdir(parents=True,exist_ok=True)
    config=protocol(); source=Path(__file__).read_bytes()
    digest=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    write_json(output/'protocol.json',{'protocol':config,'sha256':digest,'source_sha256':hashlib.sha256(source).hexdigest()})
    (output/'source').mkdir(); (output/'source'/Path(__file__).name).write_bytes(source)
    start=time.perf_counter(); level=config['level']; length=config['length']; amplitude=config['smooth_amplitude']
    references={order:reference_integral(order,length,amplitude,level) for order in config['reference_tensor_gauss_orders']}
    reference=references[config['reference_tensor_gauss_orders'][-1]]
    derivative_check=independent_reference_derivative_check(length,amplitude)
    cases=[]; equivalence=None; affine=None
    for n in config['meshes']:
        mesh=geometry(n,length,config['triangle_quadrature_order'])
        nodes,_=smooth_coordinates(mesh['vertices'],length,amplitude)
        u,du=smooth_coordinates(mesh['points'],length,amplitude); rq,rdq=exp_jet(u,du)
        local_reference=observables(rq,rdq,mesh['weights'],level)
        arrays={'vertices':mesh['vertices'],'faces':mesh['faces'],'quadrature_points':mesh['points'],
                'integration_weights':mesh['weights'],'node_algebra_coordinates':nodes,
                'reference_q':rq,'reference_dq':rdq,'reference_local_wz':local_reference['local_wz']}
        row={'n':n,'h':length/n,'node_count':len(nodes),'face_count':len(mesh['faces']),
             'nodal_interpolation_check':nodal_interpolation_check(mesh,nodes),
             'reference_action_on_common_triangle_rule':{k:v for k,v in local_reference.items() if k!='local_wz'},
             'representations':{}}
        for representation in config['representations']:
            q,dq=interpolate(mesh,nodes,representation)
            times=[]
            for _ in range(config['timing_repeats']):
                t=time.perf_counter(); interpolate(mesh,nodes,representation); times.append(time.perf_counter()-t)
            values=observables(q,dq,mesh['weights'],level)
            stats={**error_norms(q,dq,rq,rdq,mesh['weights']),
                   'kinetic':values['kinetic'],'gamma':values['gamma'],
                   'kinetic_error_against_tensor_reference':abs(values['kinetic']-reference['kinetic']),
                   'complex_action_error_against_tensor_reference':abs(values['complex_action']-reference['complex_action']),
                   'gamma_error_against_tensor_reference':abs(values['gamma']-reference['gamma']),
                   'kinetic_error_against_same_rule_reference':abs(values['kinetic']-local_reference['kinetic']),
                   'gamma_error_against_same_rule_reference':abs(values['gamma']-local_reference['gamma']),
                   'unitarity_max_error':values['unitarity_max_error'],
                   'median_evaluation_seconds':float(np.median(times)),'timing_seconds':times}
            row['representations'][representation]=stats
            arrays[representation+'_q']=q; arrays[representation+'_dq']=dq; arrays[representation+'_local_wz']=values['local_wz']
        path=output/f'n{n}.npz'; np.savez_compressed(path,**arrays); row['raw']=str(path)
        row['raw_sha256']=hashlib.sha256(path.read_bytes()).hexdigest(); cases.append(row)
        if n==config['equivariance_mesh']:
            equivalence=equivariance_check(mesh,config['equivariance_seed'])
            affine=affine_commuting_check(mesh,level,config['affine_commuting_slope'])
            eq_path=output/'equivariance_nodes.npz'
            np.savez_compressed(eq_path,node_algebra_coordinates=equivalence.pop('nodal_coordinates'))
            equivalence['raw']=str(eq_path)
            equivalence['raw_sha256']=hashlib.sha256(eq_path.read_bytes()).hexdigest()
        write_json(output/'cases.json',cases)
        print(n,{name:(stats['matrix_L2_relative_error'],stats['matrix_H1_relative_error']) for name,stats in row['representations'].items()},flush=True)
    ref_change=abs(references[64]['complex_action']-references[96]['complex_action'])
    checks={'reference_action_converged':ref_change<config['checks']['reference_action_absolute_change'],
            'reference_derivative_checked':derivative_check['matrix_derivative_max_error']<config['checks']['reference_derivative_max_error'],
            'nonzero_local_WZ':reference['wz_density_l1']>config['checks']['minimum_wz_density_l1'],
            'matched_nodal_matrices':max(value for row in cases for value in row['nodal_interpolation_check']['each_field_against_independent_node_matrices'].values())<config['checks']['nodal_matrix_max_error'],
            'quaternion_equivariance':max(v for row in equivalence['results']['normalized_quaternion'].values() for v in row.values())<config['checks']['normalized_equivariance_max_error'],
            'affine_algebra_case':max(abs(v) for v in affine['results']['algebra_exp'].values())<config['checks']['affine_exponential_max_error']}
    for representation in config['representations']:
        for norm in ('matrix_L2_relative_error','matrix_H1_relative_error'):
            values=[row['representations'][representation][norm] for row in cases]
            checks[representation+'_'+norm+'_decreases']=all(b<a for a,b in zip(values,values[1:]))
    result={'status':'NUMERICALLY_SUPPORTED_IN_TESTED_REGIME' if all(checks.values()) else 'UNRESOLVED',
            'scope':config['scope'],'protocol_sha256':digest,'source_sha256':hashlib.sha256(source).hexdigest(),
            'protocol_amendment':{'supersedes_schema':1,'reason':'Replace a tautological same-node diagnostic by evaluating both finite fields at every triangle vertex against an independent scalar matrix exponential; add missing equivariance archive hash. Original v1 archive is preserved. No field, derivative, quadrature, action or error formula changed.'},
            'device':'CPU','versions':{'python':platform.python_version(),'numpy':np.__version__},
            'timing_context':'Descriptive local CPU timings; concurrent work and hardware variation are not controlled.',
            'reference_integrals':references,'reference_complex_action_change':ref_change,
            'reference_derivative_check':derivative_check,'cases':cases,'global_equivariance':equivalence,
            'affine_commuting_control':affine,'checks':checks,
            'conclusions':['The normalized quaternion field has exact global left/right equivariance away from zero interpolation norm, independently of the chosen node coordinates.',
                           'The affine commuting control distinguishes the two finite field spaces; exponentiating affine algebra fields is exact in this control.',
                           'Accuracy and timing rankings apply only to the tested smooth field; no ensemble or universal superiority is inferred.'],
            'elapsed_seconds':time.perf_counter()-start,'completed_utc':datetime.now(timezone.utc).isoformat()}
    write_json(output/'summary.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); result=run(args.output)
    print(json.dumps(encode({'checks':result['checks'],'reference':result['reference_integrals'],'equivariance':result['global_equivariance'],'affine':result['affine_commuting_control'],'seconds':result['elapsed_seconds']}),indent=2))
