"""Global-anchor WZ quadrature for normalized quaternion finite-element fields.

The returned phase approximates the geometric WZ functional, not the old fixed
north-potential quadrature regulator. Whole-face cone tests choose two safe global
anchors. Curvature gives the action variation independently of a potential, and
is integrated to convergence. Neither adaptive order nor anchor choice is
implicitly differentiated. Constant boundary values are required. No Monte Carlo
or CFT formula is used here; all calculations default to NumPy CPU float64.
"""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from datetime import datetime,timezone
import hashlib
from importlib.metadata import version as package_version
from itertools import combinations,product
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import wzw_progress

DEFAULT_ORDERS=(7,11,17,25,37,55,81,121)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def finite(value,name):
    value=np.asarray(value)
    if not np.isfinite(value).all(): raise ValueError('nonfinite '+name)
    return value


def multiply(q,p):
    """Matrix product convention q0 I+i q.sigma: vector cross has minus sign."""
    return np.concatenate(((q[...,0]*p[...,0]-(q[...,1:]*p[...,1:]).sum(-1))[...,None],
        q[...,:1]*p[...,1:]+p[...,:1]*q[...,1:]-np.cross(q[...,1:],p[...,1:])),axis=-1)


def left_anchor(q,anchor):
    inverse=np.r_[anchor[0],-anchor[1:]]
    return multiply(inverse,q)


def exp_nodes(u):
    u=finite(u,'algebra coordinates');r=np.linalg.norm(u,axis=-1)
    return np.concatenate((np.cos(r)[...,None],np.sinc(r/np.pi)[...,None]*u),axis=-1)


def coefficient_gradient(features,weights,node_gradient):
    """Chain the geometric ambient node derivative through the exponential NN."""
    features=finite(features,'features');weights=finite(weights,'weights')
    u=features@weights;r2=(u*u).sum(-1);r=np.sqrt(r2);sinc=np.sinc(r/np.pi)
    coefficient=np.empty_like(r)
    small=r2<1e-6
    coefficient[small]=-1/3+r2[small]/30-r2[small]**2/840+r2[small]**3/45360
    coefficient[~small]=(np.cos(r[~small])-sinc[~small])/r2[~small]
    derivative=(-node_gradient[...,:1]*sinc[...,None]*u
        +sinc[...,None]*node_gradient[...,1:]
        +coefficient[...,None]*u*(u*node_gradient[...,1:]).sum(-1)[...,None])
    return finite(features.T@derivative,'coefficient curvature derivative')


def geometry(vertices,faces):
    vertices=finite(vertices,'vertices');faces=np.asarray(faces)
    if vertices.ndim!=2 or len(vertices)==0 or vertices.shape[1]<2 or faces.ndim!=2 or len(faces)==0 or faces.shape[1]!=3:
        raise ValueError('vertices and triangular faces required')
    if vertices.shape[1]>2 and np.max(abs(vertices[:,2:]))>1e-12:
        raise ValueError('XY plane embedding required; extra coordinates must vanish within 1e-12')
    if not np.issubdtype(faces.dtype,np.integer) or faces.min()<0 or faces.max()>=len(vertices):
        raise ValueError('invalid face indices')
    xy=vertices[faces,:2]
    determinants=np.linalg.det(np.stack((xy[:,1]-xy[:,0],xy[:,2]-xy[:,0]),-1))
    if np.any(determinants<=0):raise ValueError('nondegenerate positively oriented planar faces required')
    gradient=np.linalg.inv(np.concatenate((np.ones((*xy.shape[:2],1)),xy),axis=-1))[:,1:,:].transpose(0,2,1)
    edges={};orientations={}
    for face in faces:
        for a,b in ((face[0],face[1]),(face[1],face[2]),(face[2],face[0])):
            edge=tuple(sorted((int(a),int(b))));edges[edge]=edges.get(edge,0)+1
            orientations[edge]=orientations.get(edge,0)+(1 if a<b else -1)
    if any(count>2 for count in edges.values()):raise ValueError('nonmanifold face incidence')
    if any(count==2 and orientations[edge]!=0 for edge,count in edges.items()):
        raise ValueError('shared interior edges must have opposite orientations')
    boundary=np.array(sorted({v for edge,count in edges.items() if count==1 for v in edge}),int)
    return {'vertices':vertices,'faces':faces,'gradient':gradient,'area':determinants/2,'boundary':boundary}


def square_mesh(n=8,length=8.):
    vertices=np.array([(length*(i/n-.5),length*(j/n-.5)) for j in range(n+1) for i in range(n+1)])
    faces=[]
    for j in range(n):
        for i in range(n):
            a=j*(n+1)+i;b=a+1;d=a+n+1;c=d+1
            faces.extend(((a,b,c),(a,c,d)))
    return geometry(vertices,np.array(faces))


def check_nodes(mesh,nodes):
    nodes=finite(nodes,'node quaternions')
    if nodes.shape!=(len(mesh['vertices']),4) or np.max(abs(np.linalg.norm(nodes,axis=-1)-1))>2e-10:
        raise ValueError('unit node quaternions required')
    boundary=mesh['boundary']
    if len(boundary) and np.max(abs(nodes[boundary]-nodes[boundary[0]]))>2e-10:
        raise ValueError('constant boundary required for this global-anchor prescription')
    return nodes


def cone_data(mesh,nodes):
    """Enumerate all seven active subsets of each face.

    Positive conical rays equal normalized positive affine combinations. An
    interior minimizer of p.q on a face cone with negative p.q is the normalized
    projection of -p onto an active span. Otherwise a lower-dimensional boundary
    contains the minimum. Vertices are always included. Exactly dependent spans can be represented by smaller subsets. Numerically
    unresolved spans additionally receive a conservative whole-face bound,
    rather than assuming their small singular direction vanishes.
    Separately, direct affine least squares and edge/vertex extrema find the least raw norm; a
    face with zero raw norm is rejected, rather than regularized.
    """
    nodes=check_nodes(mesh,nodes);records=[];minnorm=np.inf;worst=None
    face_minima=[];unresolved_faces=set()
    for face_index,face in enumerate(mesh['faces']):
        local=nodes[face]
        face_minimum,location=minimum_convex_norm(local,return_location=True)
        face_minima.append(face_minimum)
        if face_minimum<minnorm:
            minnorm=face_minimum;worst={'face':face_index,**location}
        for count in (2,3):
            for subset in combinations(range(3),count):
                q=local[list(subset)]
                singular=np.linalg.svd(q,compute_uv=False)
                if singular[-1]>1e-11*singular[0]:
                    records.append((face_index,subset,q,np.linalg.pinv(q.T,rcond=1e-11)))
                elif not any(np.array_equal(q[i],q[j]) for i in range(count) for j in range(i)):
                    # Literal repeated vectors are the same ray; other small
                    # singular values need a conservative safety bound.
                    unresolved_faces.add(face_index)
    if not np.isfinite(minnorm) or minnorm<1e-9:
        raise ValueError('zero or unresolved whole-face interpolation norm')
    return {'nodes':nodes,'records':records,'face_minimum_raw_norm':np.array(face_minima),
        'unresolved_span_faces':np.array(sorted(unresolved_faces),int),'minimum_raw_norm':minnorm,'minimum_raw_norm_location':worst}


def anchor_margins(mesh,cone,anchors):
    anchors=finite(anchors,'anchors')
    if anchors.ndim!=2 or anchors.shape[1]!=4 or np.max(abs(np.linalg.norm(anchors,axis=-1)-1))>2e-10:
        raise ValueError('unit anchors required')
    dots=cone['nodes'][mesh['faces']]@anchors.T
    minimum=dots.min(axis=(0,1))
    for face,subset,q,pinverse in cone['records']:
        coefficients=-anchors@pinverse.T
        projection=coefficients@q
        norm=np.linalg.norm(projection,axis=-1)
        active=(coefficients.min(axis=-1)>=-1e-11)&(norm>1e-13)
        minimum[active]=np.minimum(minimum[active],-norm[active])
    for face in cone['unresolved_span_faces']:
        # A small singular value can be a genuine spherical direction, not
        # exact dependence. Never silently discard it when certifying safety.
        # m <= p.r and rmin <= |r| <=1 imply these conservative ray bounds.
        m=dots[face].min(axis=0)
        lower=np.where(m>=0,m,np.maximum(-1.,m/cone['face_minimum_raw_norm'][face]))
        minimum=np.minimum(minimum,lower)
    # No pole or geometric margin is clipped. Small negative roundoff is a
    # conservative unusable candidate, and cannot make an unsafe chart pass.
    distance_squared=2*(1+minimum)
    return {'minimum_dot':minimum,'antipodal_distance_squared':distance_squared}


def candidate_anchors(expanded=False):
    anchors=np.concatenate((np.eye(4),-np.eye(4)))
    if expanded:
        # A fixed integer grid, with no field-dependent random search.
        extra=np.array([v for v in product((-2,-1,0,1,2),repeat=4) if any(v)],float)
        extra/=np.linalg.norm(extra,axis=-1)[:,None]
        anchors=np.concatenate((anchors,extra))
    unique=[]
    for a in anchors:
        if not any(np.linalg.norm(a-b)<1e-12 for b in unique):unique.append(a)
    return np.array(unique)


def choose_anchors(mesh,nodes,minimum_distance=.05):
    if not np.isfinite(minimum_distance) or minimum_distance<=0:raise ValueError('positive anchor margin required')
    cone=cone_data(mesh,nodes)
    for expanded in (False,True):
        candidates=candidate_anchors(expanded)
        margins=anchor_margins(mesh,cone,candidates)
        order=np.argsort(-margins['antipodal_distance_squared'],kind='stable')
        safe=[i for i in order if margins['antipodal_distance_squared'][i]>minimum_distance**2]
        if len(safe)>=2:
            indices=safe[:2]
            return {'anchors':candidates[indices],'candidate_indices':indices,'expanded':expanded,
                'candidate_count':len(candidates),'minimum_dot':margins['minimum_dot'][indices],
                'whole_face_antipodal_distance':np.sqrt(margins['antipodal_distance_squared'][indices]),
                'minimum_raw_norm':cone['minimum_raw_norm'],'minimum_raw_norm_location':cone['minimum_raw_norm_location'],
                'conservative_rank_fallback_faces':len(cone['unresolved_span_faces'])}
    raise ValueError('fixed candidate sets do not provide two whole-face safe anchors; no clipping or result accepted')


def triangle_rule(order):
    if isinstance(order,bool) or not isinstance(order,(int,np.integer)) or order<1:raise ValueError('positive quadrature order required')
    x,w=np.polynomial.legendre.leggauss(order);x=(x+1)/2;w=w/2
    bary=np.array([[1-u,u*(1-v),u*v] for u in x for v in x])
    weight=np.array([2*u*wu*wv for u,wu in zip(x,w) for wv in w])
    return bary,weight


def field_jet(mesh,nodes,bary,face_indices=None):
    indices=np.arange(len(mesh['faces'])) if face_indices is None else np.asarray(face_indices)
    local=nodes[mesh['faces'][indices]]
    raw=np.einsum('qi,fia->fqa',bary,local)
    draw=np.einsum('fid,fia->fda',mesh['gradient'][indices],local)[:,None]
    norm=np.linalg.norm(raw,axis=-1)
    if np.any(norm<=0) or not np.isfinite(norm).all():raise ValueError('undefined normalized field')
    q=raw/norm[...,None]
    dq=(draw-q[...,None,:]*(q[...,None,:]*draw).sum(-1)[...,None])/norm[...,None,None]
    return q,dq,norm


def north_density(q,dq):
    """Unclipped potential, evaluated only in a previously certified safe chart."""
    v=q[...,1:];s2=(v*v).sum(-1);s=np.sqrt(s2);coefficient=np.empty_like(s)
    north=(s2<1e-6)&(q[...,0]>0)
    coefficient[north]=(1/3+s2[north]/10+3*s2[north]**2/56+5*s2[north]**3/144)/np.pi
    regular=~north
    if np.any(s[regular]<=0):raise ValueError('north potential at excluded pole')
    r=np.arctan2(s[regular],q[...,0][regular])
    coefficient[regular]=(2*r-np.sin(2*r))/(4*np.pi*s[regular]**3)
    return finite(coefficient*(v*np.cross(dq[...,0,1:],dq[...,1,1:])).sum(-1),'north density')


def curvature_covector(q,dq):
    """n.V = det(q,V,q_x,q_y), valid also at either target pole."""
    x,y=dq[...,0,:],dq[...,1,:]
    cross=np.cross(x[...,1:],y[...,1:])
    n0=-(q[...,1:]*cross).sum(-1)
    nv=q[...,:1]*cross+x[...,:1]*np.cross(y[...,1:],q[...,1:])-y[...,:1]*np.cross(x[...,1:],q[...,1:])
    return np.concatenate((n0[...,None],nv),axis=-1)


def minimum_convex_norm(raw,return_location=False):
    """Whole-triangle affine norm from direct geometry, not Gram equations.

    Vertices, stationary edge points and the stationary affine-plane point
    exhaust the minimum. Solving in the original four-dimensional space avoids
    squaring the condition number of a thin triangle. If the affine plane has
    rank one, a minimizing segment meets an edge, which is already checked.
    """
    raw=finite(raw,'affine subtriangle')
    if raw.shape!=(3,4):raise ValueError('three raw four-vectors required')
    candidates=[(float(np.linalg.norm(raw[i])),np.eye(3)[i]) for i in range(3)]
    for i,j in ((0,1),(1,2),(2,0)):
        direction=raw[j]-raw[i];squared=float(direction@direction)
        if squared>0:
            t=-float(raw[i]@direction)/squared
            if 0<=t<=1:
                bary=np.zeros(3);bary[i]=1-t;bary[j]=t
                candidates.append((float(np.linalg.norm(raw[i]+t*direction)),bary))
    matrix=np.stack((raw[1]-raw[0],raw[2]-raw[0]),axis=-1)
    point=np.linalg.lstsq(matrix,-raw[0],rcond=1e-14)[0]
    if point.min()>=-1e-12 and point.sum()<=1+1e-12:
        candidates.append((float(np.linalg.norm(raw[0]+matrix@point)),np.r_[1-point.sum(),point]))
    minimum,bary=min(candidates,key=lambda item:item[0])
    if not np.isfinite(minimum) or minimum<1e-9:
        raise ValueError('zero or numerically unresolved whole-triangle normalization')
    if return_location:return minimum,{'affine_weights':bary.tolist(),'method':'direct affine least squares plus edge/vertex extrema'}
    return minimum


def integration_cells(mesh,nodes,relative_span=.75,max_depth=12):
    """Subdivide in parameter space, without changing the original NN field.

    Each cell stores barycentric coordinates in the original triangle. Its raw
    affine diameter is made small compared with its whole-cell minimum norm.
    This prevents a narrow normalization feature from escaping a fixed point
    rule. Subsequent order refinement still supplies empirical error indicators.
    """
    if not np.isfinite(relative_span) or relative_span<=0 or isinstance(max_depth,bool) or not isinstance(max_depth,(int,np.integer)) or max_depth<0:
        raise ValueError('finite positive span and integer nonnegative maximum depth required')
    stack=[(i,np.eye(3),0) for i in range(len(mesh['faces']))];cells=[]
    while stack:
        face,bary,depth=stack.pop();raw=bary@nodes[mesh['faces'][face]]
        minnorm=minimum_convex_norm(raw)
        diameter=max(np.linalg.norm(raw[i]-raw[j]) for i,j in ((0,1),(1,2),(2,0)))
        if diameter<=relative_span*minnorm:
            cells.append((face,bary,4.**(-depth),depth))
        elif depth>=max_depth:
            raise ValueError('subdivision did not resolve affine normalization before maximum depth')
        else:
            a,b,c=bary;ab=(a+b)/2;bc=(b+c)/2;ca=(c+a)/2
            for vertices in ((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)):
                stack.append((face,np.array(vertices),depth+1))
    return {'face':np.array([x[0] for x in cells]),'bary':np.array([x[1] for x in cells]),
        'area_fraction':np.array([x[2] for x in cells]),'depth':np.array([x[3] for x in cells]),
        'relative_raw_span':relative_span,'maximum_allowed_depth':max_depth}


def integrate_order(mesh,nodes,anchors,order,batch_faces=16,cells=None,kinetic_level=None):
    if isinstance(batch_faces,bool) or not isinstance(batch_faces,(int,np.integer)) or batch_faces<=0:
        raise ValueError('positive integer batch_faces required')
    bary,weights=triangle_rule(order);gammas=np.zeros(len(anchors));node_gradient=np.zeros_like(nodes)
    kinetic=0.;kinetic_gradient=np.zeros_like(nodes)
    if kinetic_level is not None and (not np.isfinite(kinetic_level) or kinetic_level<=0):raise ValueError('positive finite kinetic level required')
    if cells is None:cells=integration_cells(mesh,nodes)
    for start in range(0,len(cells['face']),batch_faces):
        take=slice(start,start+batch_faces);index=cells['face'][take]
        original_bary=np.einsum('qi,fij->fqj',bary,cells['bary'][take])
        local_nodes=nodes[mesh['faces'][index]]
        raw=np.einsum('fqi,fia->fqa',original_bary,local_nodes)
        draw=np.einsum('fid,fia->fda',mesh['gradient'][index],local_nodes)[:,None]
        norm=np.linalg.norm(raw,axis=-1)
        if np.any(norm<=0):raise ValueError('singular normalized field')
        q=raw/norm[...,None]
        dq=(draw-q[...,None,:]*(q[...,None,:]*draw).sum(-1)[...,None])/norm[...,None,None]
        area=mesh['area'][index]*cells['area_fraction'][take]
        for i,anchor in enumerate(anchors):
            density=north_density(left_anchor(q,anchor),left_anchor(dq,anchor))
            gammas[i]+=np.einsum('f,q,fq->',area,weights,density)
        n=curvature_covector(q,dq)
        local=np.einsum('f,q,fqi,fqa->fia',area,weights,original_bary,n/norm[...,None])/np.pi
        np.add.at(node_gradient,mesh['faces'][index].reshape(-1),local.reshape(-1,4))
        if kinetic_level is not None:
            squared=(dq*dq).sum(axis=(-1,-2))
            kinetic+=kinetic_level/(4*np.pi)*np.einsum('f,q,fq->',area,weights,squared)
            t=(q[...,None,:]*draw).sum(-1)/norm[...,None]
            correction=squared[...,None]*q+(t[...,None]*dq).sum(-2)
            direct=np.einsum('fid,fqda->fqia',mesh['gradient'][index],dq)
            force=(direct-original_bary[...,None]*correction[...,None,:])/norm[...,None,None]
            local_kinetic=kinetic_level/(2*np.pi)*np.einsum('f,q,fqia->fia',area,weights,force)
            np.add.at(kinetic_gradient,mesh['faces'][index].reshape(-1),local_kinetic.reshape(-1,4))
    node_gradient-=nodes*(node_gradient*nodes).sum(-1)[...,None]
    node_gradient[mesh['boundary']]=0
    if kinetic_level is not None:
        kinetic_gradient-=nodes*(kinetic_gradient*nodes).sum(-1)[...,None]
        kinetic_gradient[mesh['boundary']]=0
        return finite(gammas,'anchor integrals'),finite(node_gradient,'curvature node derivative'),float(finite(kinetic,'kinetic integral')),finite(kinetic_gradient,'kinetic node derivative')
    return finite(gammas,'anchor integrals'),finite(node_gradient,'curvature node derivative')


def adaptive_wz(mesh,nodes,level,orders=DEFAULT_ORDERS,phase_tolerance=1e-7,
                gradient_tolerance=1e-7,minimum_anchor_distance=.05,kinetic_factor=1.,progress_task=None):
    if isinstance(level,bool) or int(level)!=level or level<1:raise ValueError('positive integer WZ level required')
    if len(orders)<3 or any(b<=a for a,b in zip(orders,orders[1:])):raise ValueError('at least three increasing orders required')
    if min(phase_tolerance,gradient_tolerance)<=0 or not np.isfinite([phase_tolerance,gradient_tolerance]).all():raise ValueError('finite positive tolerances required')
    selected=choose_anchors(mesh,nodes,minimum_anchor_distance);anchors=selected['anchors']
    cells=integration_cells(mesh,nodes)
    selected['integration_cell_count']=len(cells['face'])
    selected['integration_maximum_depth']=int(cells['depth'].max())
    history=[];previous=None;passes=0;converged=False
    for order in orders:
        gammas,gradient,kinetic,kinetic_gradient=integrate_order(mesh,nodes,anchors,order,cells=cells,kinetic_level=kinetic_factor*level)
        phases=np.exp(-1j*level*gammas)
        winding=int(np.rint((gammas[0]-gammas[1])/(2*np.pi)))
        gap=float(abs(gammas[0]-gammas[1]-2*np.pi*winding))
        row={'order':int(order),'gamma':gammas.tolist(),'phase_real':phases.real.tolist(),'phase_imag':phases.imag.tolist(),
             'anchor_phase_difference':float(abs(phases[0]-phases[1])),
             'anchor_gamma_difference_mod_2pi':gap,'anchor_integer_difference':winding,
             'curvature_gradient_norm':float(np.linalg.norm(gradient)),'kinetic':kinetic,'kinetic_gradient_norm':float(np.linalg.norm(kinetic_gradient))}
        if previous is not None:
            delta=float(np.max(abs(gammas-previous[0])))
            gd=float(np.linalg.norm(gradient-previous[1])/max(1.,np.linalg.norm(gradient)))
            kd=abs(kinetic-previous[2])/max(1.,abs(kinetic))
            kgd=float(np.linalg.norm(kinetic_gradient-previous[3])/max(1.,np.linalg.norm(kinetic_gradient)))
            row.update(kinetic_relative_order_change=kd,kinetic_gradient_relative_order_change=kgd,gamma_order_change=delta,phase_order_change=float(np.max(abs(phases-np.exp(-1j*level*previous[0])))),curvature_gradient_relative_order_change=gd)
            good=level*delta<phase_tolerance and level*gap<phase_tolerance and gd<gradient_tolerance and kd<gradient_tolerance and kgd<gradient_tolerance
            passes=passes+1 if good else 0
        history.append(row);previous=(gammas,gradient,kinetic,kinetic_gradient)
        if progress_task is not None:progress_task.advance()
        if passes>=2:converged=True;break
    return {'selection':selected,'history':history,'gamma':float(gammas[0]),'phase':complex(phases[0]),
        'node_gradient':gradient,'kinetic':kinetic,'kinetic_node_gradient':kinetic_gradient,'converged':converged,'valid':converged,'status':'NUMERICALLY_SUPPORTED_IN_TESTED_REGIME' if converged else 'UNRESOLVED',
        'error_scope':'Two successive quadrature changes and two-anchor agreement are numerical error indicators, not rigorous integration bounds.',
        'gradient_scope':'Curvature variation of the geometric WZ functional approximated by quadrature; not the exact derivative of the saved fixed-rule B_N regulator.',
        'continuum_or_central_charge_validated':False}


def sampled_margin_check(mesh,nodes,selection,seed=912711,samples_per_face=512):
    rng=np.random.default_rng(seed);bary=rng.dirichlet(np.ones(3),samples_per_face)
    # This empirical check never selects or certifies an anchor.
    q,_,_=field_jet(mesh,nodes,bary)
    actual=(q@selection['anchors'].T).min(axis=(0,1))
    gap=actual-selection['minimum_dot']
    return {'seed':seed,'samples_per_face':samples_per_face,'minimum_sample_dot':actual.tolist(),
        'sample_minus_whole_face_lower_bound':gap.tolist(),'pass':bool(np.all(gap>=-1e-10))}


def counterexample(mesh,epsilon,amplitude=.3):
    boundary=set(mesh['boundary'].tolist())
    interior=[i for i,face in enumerate(mesh['faces']) if all(int(v) not in boundary for v in face)]
    if not interior:raise ValueError('counterexample needs an all-interior face')
    index=interior[0];bary=triangle_rule(5)[0][17]
    vectors=np.array([[amplitude,0.,epsilon],[0.,amplitude,epsilon],[-bary[0]*amplitude/bary[2],-bary[1]*amplitude/bary[2],epsilon]])
    norms=(vectors*vectors).sum(-1)
    if np.any(norms>=1):raise ValueError('counterexample amplitude outside sphere chart')
    nodes=np.zeros((len(mesh['vertices']),4));nodes[:,0]=1
    nodes[mesh['faces'][index]]=np.column_stack((-np.sqrt(1-norms),vectors))
    return nodes,{'face':index,'barycentric_pole_location':bary.tolist(),'amplitude':amplitude,'epsilon':epsilon}


def geodesic(nodes,tangent,t):
    tangent=finite(tangent,'tangent')
    if tangent.shape!=nodes.shape or np.max(abs((tangent*nodes).sum(-1)))>1e-10:raise ValueError('tangent node variation required')
    speed=np.linalg.norm(tangent,axis=-1)
    return np.cos(t*speed)[...,None]*nodes+t*np.sinc(t*speed/np.pi)[...,None]*tangent


def jsonable(value):
    if isinstance(value,np.ndarray):return jsonable(value.tolist())
    if isinstance(value,np.generic):return jsonable(value.item())
    if isinstance(value,complex):return {'real':value.real,'imag':value.imag}
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [jsonable(v) for v in value]
    return value


def load_archive(path):
    path=Path(path);metadata=json.loads((path/'metadata.json').read_text())
    protocol_text=(path/'protocol.json').read_text(encoding='utf-8')
    protocol=json.loads(protocol_text);record=dict(metadata['protocol']);claimed=record.pop('sha256')
    if record!=protocol or hashlib.sha256(protocol_text.encode()).hexdigest()!=claimed:raise ValueError('original protocol mismatch')
    for name,digest in metadata['source_sha256'].items():
        if sha(path/'source'/name)!=digest:raise ValueError('original source mismatch')
    with np.load(path/'samples.npz',allow_pickle=False) as saved:
        if json.loads(str(saved['metadata_json']))!=metadata:raise ValueError('embedded metadata mismatch')
        data={name:np.array(saved[name],copy=True) for name in ('weights','features','field','faces','vertices','phase','gamma','kinetic')}
    for name,value in data.items():finite(value,'archived '+name)
    config=metadata['config']
    if config['interpolation']!='quaternion' or config['coordinates']!='exp':raise ValueError('this replay requires exponential nodes and normalized quaternion interpolation')
    selection=[(chain,index) for chain in range(data['weights'].shape[0]) for index in (0,data['weights'].shape[1]-1)]
    mesh=geometry(data['vertices'],data['faces'])
    return data,metadata,selection,mesh


def run(archive,output,orders=DEFAULT_ORDERS,progress=None,smoke=False):
    started=time.perf_counter();archive=Path(archive);output=Path(output)
    if output.exists():raise FileExistsError('preserve existing geometric WZ evidence')
    data,metadata,selection,mesh=load_archive(archive)
    source_names=(Path(__file__).name,'wzw_progress.py')
    source_bytes={name:(Path(wzw_progress.__file__) if name == 'wzw_progress.py' else Path(__file__).with_name(name)).read_bytes() for name in source_names}
    output.mkdir(parents=True);(output/'source').mkdir()
    for name,raw in source_bytes.items():(output/'source'/name).write_bytes(raw)
    epsilons=() if smoke else (.03,.01,.003,.001,0.,-.001)
    if smoke:selection=selection[:1]
    (output/'input_source').mkdir()
    for name,digest in metadata['source_sha256'].items():
        source=(archive/'source'/name).read_bytes()
        if hashlib.sha256(source).hexdigest()!=digest:raise ValueError('input source changed before copying')
        (output/'input_source'/name).write_bytes(source)
    (output/'input_protocol.json').write_bytes((archive/'protocol.json').read_bytes())
    protocol={'utc':datetime.now(timezone.utc).isoformat(),'scope':'Global-anchor geometric WZ repair on explicit pole family and first/last fields; no new Monte Carlo or old-ensemble overwrite.',
        'source_sha256':{name:hashlib.sha256(raw).hexdigest() for name,raw in source_bytes.items()},
        'execution_mode':'one representative archived field progress smoke' if smoke else 'six pole-family fields plus first/last eight archived fields',
        'source_capture':'before any reconstructed field, pole family, anchor choice or integral evaluation',
        'original_archive_sha256':sha(archive/'samples.npz'),'original_protocol_byte_sha256':sha(archive/'protocol.json'),
        'original_sources_verified':metadata['source_sha256'],'selection':selection,'config':metadata['config'],
        'counterexample_epsilons':epsilons,'counterexample_amplitude':.3,'counterexample_mesh_n':4,'counterexample_length':4.,'counterexample_bary_index':17,'quadrature_orders':orders,
        'subdivision':'original-face barycentric midpoints until raw diameter <=.75 times whole-cell minimum raw norm; depth cap12; original field retained',
        'phase_tolerance':1e-7,'gradient_tolerance':1e-7,'successive_successes_required':2,
        'minimum_whole_face_anchor_distance':.05,'anchor_candidates':'plus/minus basis, then deterministic normalized integer [-2,2]^4 grid if needed',
        'margin_check':'all seven nonempty active subsets of every face; direct affine raw-norm least squares plus edge/vertex minima; no Gram normal equations',
        'new_phase_is_old_fixed_rule':False,'curvature_gradient_is_derivative_of_fixed_rule':False,
        'runtime':{'python':platform.python_version(),'numpy':np.__version__,'Rich':package_version('Rich'),'tqdm':package_version('tqdm'),'device':'cpu'}}
    raw=json.dumps(jsonable(protocol),sort_keys=True,indent=2,allow_nan=False).encode()+b'\n'
    (output/'protocol.json').write_bytes(raw)
    family_mesh=square_mesh(4,4.)
    arrays={'family_vertices':family_mesh['vertices'],'family_faces':family_mesh['faces'],'vertices':data['vertices'],'faces':data['faces'],'features':data['features'],'selection':np.array(selection)}
    cases=[]
    for epsilon in epsilons:
        nodes,description=counterexample(family_mesh,epsilon);cases.append(('pole_'+str(epsilon),family_mesh,nodes,description))
    for chain,index in selection:
        weights=data['weights'][chain,index];nodes=exp_nodes(data['features']@weights)
        error=float(np.max(abs(nodes-data['field'][chain,index])))
        if error>2e-12:raise ValueError('saved node/features replay mismatch')
        cases.append((f'chain{chain}_sample{index}',mesh,nodes,{'chain':chain,'sample':index,'node_replay_error':error,
            'original_kinetic':float(data['kinetic'][chain,index])*metadata['config']['kinetic_factor'],'original_gamma':float(data['gamma'][chain,index]),'original_phase':complex(data['phase'][chain,index])}))
    results={}
    manager=progress.task('Geometric fields',total=len(cases),unit='fields') if progress else nullcontext(None)
    with manager as case_task:
        for name,case_mesh,nodes,description in cases:
            begin=time.perf_counter();arrays[name+'_nodes']=nodes
            integration_task=progress.task('Quadrature '+name,total=None,unit='orders') if progress else nullcontext(None)
            try:
                with integration_task as task:
                    result=adaptive_wz(case_mesh,nodes,metadata['config']['level'],orders=orders,
                        kinetic_factor=metadata['config']['kinetic_factor'],progress_task=task)
                result['sampled_margin_check']=sampled_margin_check(case_mesh,nodes,result['selection'])
                result['valid']=bool(result['converged'] and result['sampled_margin_check']['pass'])
                result['description']=description;result['elapsed_seconds']=time.perf_counter()-begin
                arrays[name+'_node_gradient']=result.pop('node_gradient')
                arrays[name+'_kinetic_node_gradient']=result.pop('kinetic_node_gradient')
                arrays[name+'_anchors']=result['selection']['anchors']
                if 'chain' in description:
                    parameters=data['weights'][description['chain'],description['sample']]
                    arrays[name+'_coefficient_gradient']=coefficient_gradient(data['features'],parameters,arrays[name+'_node_gradient'])
                    result['new_vs_saved_phase_difference']=float(abs(result['phase']-description['original_phase']))
                    result['new_minus_saved_kinetic']=result['kinetic']-description['original_kinetic']
                    arrays[name+'_kinetic_coefficient_gradient']=coefficient_gradient(data['features'],parameters,arrays[name+'_kinetic_node_gradient'])
                print(name,'valid',result['valid'],'order',result['history'][-1]['order'],
                    'anchor phase difference',result['history'][-1]['anchor_phase_difference'],flush=True)
            except (ValueError,ArithmeticError) as error:
                # Preserve an explicit failed field rather than silently discard
                # it or normalize an ensemble over only successful evaluations.
                result={'description':description,'valid':False,'converged':False,
                    'status':'UNRESOLVED','failure':str(error),'elapsed_seconds':time.perf_counter()-begin}
            results[name]=result
            (output/'partial_results.json').write_text(json.dumps(jsonable(results),indent=2,allow_nan=False)+'\n',encoding='utf-8')
            np.savez_compressed(output/'raw_partial.npz',**arrays)
            if case_task is not None:case_task.advance()
    np.savez_compressed(output/'raw.npz',**arrays)
    summary={'protocol_sha256':hashlib.sha256(raw).hexdigest(),'raw_sha256':sha(output/'raw.npz'),
        'results':results,'all_converged':all(r['valid'] for r in results.values()),
        'scope':protocol['scope'],'elapsed_seconds':time.perf_counter()-started,
        'status':'NUMERICALLY_SUPPORTED_IN_TESTED_REGIME' if all(r['valid'] for r in results.values()) else 'UNRESOLVED',
        'old_phase_reweighting_and_old_Stein_score_remain_different_regulator':True,
        'full_geometric_action_requires_kinetic_reweighting_and_new_phase_on_old_samples':True,
        'representative_replay_does_not_establish_reweighting_overlap':True}
    (output/'summary.json').write_text(json.dumps(jsonable(summary),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--orders',type=int,nargs='+',default=DEFAULT_ORDERS)
    parser.add_argument('--smoke',action='store_true',help='one real archived field, before the full deterministic replay')
    args=parser.parse_args()
    from wzw_progress import progress_run
    with progress_run('NN WZW geometry',description='Global-anchor action and curvature quadrature on saved fields') as progress:
        result=run(args.archive,args.output,tuple(args.orders),progress=progress,smoke=args.smoke)
        if not result['all_converged']:raise RuntimeError('one or more fields failed geometric integration; preserved in summary')
    progress_evidence={'terminal_session_status':progress.session_status}
    (args.output/'progress_audit.json').write_text(json.dumps(progress_evidence,indent=2)+'\n',encoding='utf-8')
