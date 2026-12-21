"""Bounded CPU Metropolis sampling of a geometric finite NN kinetic action.

The base measure is product Haar on free SU(2) nodes. Symmetric group increments
need no coordinate Jacobian. NN coefficients are reconstructed from the nodes.
Unresolved quadrature aborts the run; it is never a Metropolis rejection.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict,dataclass
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import wzw_progress
import direct_wzw_geometric_wz as geometry


class IntegrationFailure(RuntimeError):
    """The deterministic action could not be evaluated to its frozen tolerance."""


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_action_sum(values,name):
    """Do not interpret finite-input arithmetic overflow as an MH rejection."""
    with np.errstate(over='ignore',invalid='ignore'):
        total=float(np.sum(values,dtype=np.float64))
    if not np.isfinite(total):raise IntegrationFailure('nonfinite '+name)
    return total


class GeometricKinetic:
    """Face action with geometry-driven subdivision and two refinement checks."""
    def __init__(self,mesh,level,orders=(3,5,7,11,17,25),tolerance=1e-9):
        if not np.isfinite(level) or level<=0:raise ValueError('positive kinetic level required')
        if len(orders)<3 or any(isinstance(x,bool) or int(x)!=x or x<1 for x in orders) or any(b<=a for a,b in zip(orders,orders[1:])):
            raise ValueError('at least three increasing positive integer orders required')
        if not np.isfinite(tolerance) or tolerance<=0:raise ValueError('positive tolerance required')
        self.mesh,self.level,self.orders,self.tolerance=mesh,float(level),tuple(orders),float(tolerance)
        self.rules={order:geometry.triangle_rule(order) for order in self.orders}
        self.calls=0;self.order_evaluations=0;self.maximum_cells=0;self.maximum_order=0

    def evaluate(self,nodes,face_indices=None):
        geometry.check_nodes(self.mesh,nodes)
        indices=np.arange(len(self.mesh['faces'])) if face_indices is None else np.asarray(face_indices,int)
        if indices.ndim!=1 or not len(indices) or len(np.unique(indices))!=len(indices) or indices.min()<0 or indices.max()>=len(self.mesh['faces']):
            raise ValueError('distinct nonempty face indices required')
        submesh={**self.mesh,'faces':self.mesh['faces'][indices],
                 'gradient':self.mesh['gradient'][indices],'area':self.mesh['area'][indices]}
        # The subdivider certifies whole-cell affine normalization; it never
        # changes the interpolated NN field or the sampling measure.
        try:cells=geometry.integration_cells(submesh,nodes)
        except (ValueError,ArithmeticError) as error:
            raise IntegrationFailure('whole-face kinetic geometry is unresolved') from error
        self.calls+=1;self.maximum_cells=max(self.maximum_cells,len(cells['face']))
        local=nodes[submesh['faces'][cells['face']]]
        grad=submesh['gradient'][cells['face']]
        draw=np.einsum('fid,fia->fda',grad,local)[:,None]
        area=submesh['area'][cells['face']]*cells['area_fraction']
        history=[];resolved=np.zeros(len(indices),bool);result=np.empty(len(indices))
        for order in self.orders:
            bary,weight=self.rules[order]
            original=np.einsum('qi,fij->fqj',bary,cells['bary'])
            raw=np.einsum('fqi,fia->fqa',original,local)
            norm=np.linalg.norm(raw,axis=-1)
            if not np.isfinite(norm).all() or np.any(norm<=0):raise IntegrationFailure('undefined kinetic field')
            q=raw/norm[...,None]
            dq=(draw-q[...,None,:]*(q[...,None,:]*draw).sum(-1)[...,None])/norm[...,None,None]
            value=self.level/(4*np.pi)*np.einsum('q,fq,f->f',weight,(dq*dq).sum(axis=(-1,-2)),area)
            values=np.bincount(cells['face'],weights=value,minlength=len(indices))
            if not np.isfinite(values).all() or np.any(values<0):raise IntegrationFailure('nonfinite or negative face action')
            history.append(values);self.order_evaluations+=1;self.maximum_order=max(self.maximum_order,order)
            if len(history)>=3:
                scale=self.tolerance*(1+np.maximum.reduce(history[-3:]))
                ready=(~resolved)&(abs(history[-1]-history[-2])<=scale)&(abs(history[-2]-history[-3])<=scale)
                # Each face is fixed at its own first converged order, independent
                # of the other requested faces, so cached energies define a potential.
                result[ready]=values[ready];resolved|=ready
                if np.all(resolved):return result
        raise IntegrationFailure('kinetic quadrature did not satisfy both frozen refinement checks')

    def diagnostics(self):
        return {'action_calls':self.calls,'order_evaluations':self.order_evaluations,
                'maximum_cells':self.maximum_cells,'maximum_order':self.maximum_order}


def group_increment(rng,maximum_angle):
    """Inversion-symmetric increment distribution, with uniform S2 direction."""
    if not np.isfinite(maximum_angle) or not 0<maximum_angle<np.pi:
        raise ValueError('proposal angle must lie strictly between zero and pi')
    vector=rng.normal(size=3);norm=np.linalg.norm(vector)
    if not np.isfinite(norm) or norm==0:raise RuntimeError('undefined proposal axis')
    angle=rng.uniform(-maximum_angle,maximum_angle)
    return np.r_[np.cos(angle),np.sin(angle)*vector/norm]


class HaarMetropolis:
    def __init__(self,action,rng,maximum_angle=.7,nodes=None):
        self.action,self.rng,self.maximum_angle=action,rng,maximum_angle
        count=len(action.mesh['vertices'])
        self.free=np.setdiff1d(np.arange(count),action.mesh['boundary'])
        if not len(self.free):raise ValueError('at least one free node required')
        self.nodes=np.tile([1.,0,0,0],(count,1)) if nodes is None else np.array(nodes,float,copy=True)
        self.face_energy=action.evaluate(self.nodes)
        finite_action_sum(self.face_energy,'initial total action')
        self.incident={int(v):np.flatnonzero((action.mesh['faces']==v).any(axis=1)) for v in self.free}
        self.accepted=0;self.proposed=0;self.last_proposal=None
        self.transitions=[];self.proposal_nodes=[]

    def total_action(self):
        return finite_action_sum(self.face_energy,'current total action')

    def step(self):
        self.total_action()
        node=int(self.rng.choice(self.free))
        proposed=self.nodes.copy()
        proposed[node]=geometry.multiply(group_increment(self.rng,self.maximum_angle),self.nodes[node])
        proposed[node]/=np.linalg.norm(proposed[node])
        self.last_proposal=proposed.copy()
        incident=self.incident[node]
        # An integration failure propagates before state, acceptance count, or
        # attempted-transition count can be mistaken for a valid rejection.
        new=self.action.evaluate(proposed,incident)
        candidate_energy=self.face_energy.copy();candidate_energy[incident]=new
        finite_action_sum(candidate_energy,'proposed total action')
        delta=finite_action_sum(new-self.face_energy[incident],'proposal action difference')
        accepted=np.log(self.rng.random())<min(0.,-delta)
        self.proposed+=1
        self.transitions.append((node,bool(accepted),delta))
        self.proposal_nodes.append(proposed.copy())
        if accepted:
            self.nodes=proposed;self.face_energy[incident]=new;self.accepted+=1
        return bool(accepted)

    def sweep(self):
        # Random scan with replacement; the same node law is used in either
        # direction of each transition, so a sweep is a valid kernel composition.
        return sum(self.step() for _ in self.free)


def principal_log(nodes):
    nodes=np.asarray(nodes,float)
    if nodes.shape[-1]!=4 or not np.isfinite(nodes).all() or np.max(abs(np.linalg.norm(nodes,axis=-1)-1))>2e-10:
        raise ValueError('unit quaternion input required')
    radius=np.linalg.norm(nodes[...,1:],axis=-1)
    if np.any((radius==0)&(nodes[...,0]<0)):raise ValueError('principal log undefined at the exact south pole')
    angle=np.arctan2(radius,nodes[...,0])
    factor=np.divide(angle,radius,out=np.ones_like(angle),where=radius>0)
    return factor[...,None]*nodes[...,1:]


def sine_features(mesh,n):
    xy=mesh['vertices'][:,:2];length=np.ptp(xy,axis=0)
    unit=(xy-xy.min(axis=0))/length
    features=np.column_stack([np.sin(np.pi*p*unit[:,0])*np.sin(np.pi*q*unit[:,1])
                              for q in range(1,n) for p in range(1,n)])
    features[mesh['boundary']]=0
    free=np.setdiff1d(np.arange(len(xy)),mesh['boundary'])
    if features.shape[1]!=len(free) or np.linalg.matrix_rank(features[free])!=len(free):
        raise ValueError('full-rank nodal Fourier features required')
    return features,free,np.linalg.inv(features[free])


def matrix(nodes):
    pauli=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)
    return nodes[...,0,None,None]*np.eye(2)+1j*np.einsum('...a,aij->...ij',nodes[...,1:],pauli)


def point_field(mesh,nodes,point):
    for face in mesh['faces']:
        bary=np.linalg.solve(np.vstack((np.ones(3),mesh['vertices'][face,:2].T)),np.r_[1.,point])
        if bary.min()>=-1e-12:
            raw=bary@nodes[face]
            norm=np.linalg.norm(raw)
            if not np.isfinite(norm) or norm<=0:raise ValueError('undefined probe field')
            return raw/norm
    raise ValueError('probe lies outside the mesh')


@dataclass(frozen=True)
class Config:
    n:int=2
    length:float=8.
    level:int=8
    chains:int=1
    warmup:int=0
    samples:int=20
    seed:int=202609101
    maximum_angle:float=.7
    tolerance:float=1e-9
    orders:tuple=(3,5,7,11,17,25)
    maximum_seconds:float=240.
    record_phase:bool=False

    def validate(self):
        for name in ('n','level','chains','samples','seed'):
            value=getattr(self,name)
            if isinstance(value,bool) or int(value)!=value or value<1:raise ValueError(name+' must be a positive integer')
        if self.n<2 or self.n>8:raise ValueError('bounded prototype permits meshes n=2 through n=8')
        if isinstance(self.warmup,bool) or int(self.warmup)!=self.warmup or self.warmup<0:raise ValueError('invalid warmup')
        if not np.isfinite([self.length,self.maximum_seconds,self.maximum_angle,self.tolerance]).all() or min(self.length,self.maximum_seconds,self.tolerance)<=0 or not 0<self.maximum_angle<np.pi:
            raise ValueError('invalid finite positive sampler controls')


def run(config,output,progress):
    config.validate();output=Path(output);output.mkdir(parents=True,exist_ok=False)
    sources=('direct_wzw_geometric_metropolis.py','direct_wzw_geometric_wz.py','wzw_progress.py')
    protocol={'created_utc':datetime.now(timezone.utc).isoformat(),'config':asdict(config),
        'python':platform.python_version(),'numpy':np.__version__,'device':'cpu',
        'sources':{name:sha((Path(wzw_progress.__file__) if name == 'wzw_progress.py' else Path(__file__).with_name(name))) for name in sources},
        'measure':'product Haar times exp(-deterministic geometric kinetic action)',
        'quadrature':'original normalized affine NN field, whole-cell norm subdivision, two successive facewise order checks',
        'proposal':'uniform free node; uniform angle on [-maximum_angle,maximum_angle] and uniform S2 axis; random-scan sweep',
        'nn':'full-rank nodal sine features, exponential map at nodes, normalized affine interpolation inside faces',
        'failure_policy':'abort and save last valid state plus unresolved proposal; never reject or drop failed integration',
        'comparison_gate':{'one_node_observables':['q0','q0_squared','principal_radius_squared'],
            'absolute_z_max':5.,'rhat_max':1.1,'ess_min':100,'blocks':[32,64]},
        'scope':'finite NN positive-action sampler control and bounded smoke; no central-charge or continuum claim'}
    payload=json.dumps(protocol,indent=2,allow_nan=False)+'\n'
    (output/'protocol.json').write_bytes(payload.encode('utf-8'))
    (output/'source').mkdir()
    for name in sources:shutil.copy2((Path(wzw_progress.__file__) if name == 'wzw_progress.py' else Path(__file__).with_name(name)),output/'source'/name)
    mesh=geometry.square_mesh(config.n,config.length)
    features,free,inverse=sine_features(mesh,config.n)
    started=time.perf_counter();all_records=[];diagnostics=[];sampler=None
    replay_error=0.;phase_histories=[];all_transitions=[];all_proposals=[]
    record_names=('nodes','weights','kinetic','matrix_pair')+(('phase',) if config.record_phase else ())
    try:
        for chain in range(config.chains):
            rng=np.random.default_rng(config.seed+104729*chain)
            action=GeometricKinetic(mesh,config.level,config.orders,config.tolerance)
            sampler=HaarMetropolis(action,rng,config.maximum_angle)
            records=[];all_records.append(records)
            with progress.task('Chain '+str(chain+1),total=config.warmup+config.samples,unit='sweeps') as task:
                for sweep in range(config.warmup+config.samples):
                    if time.perf_counter()-started>config.maximum_seconds:
                        raise RuntimeError('frozen CPU time limit reached; incomplete run preserved')
                    sampler.sweep()
                    if sweep>=config.warmup:
                        weights=inverse@principal_log(sampler.nodes)[free]
                        reconstructed=geometry.exp_nodes(features@weights)
                        error=float(np.max(abs(matrix(reconstructed)-matrix(sampler.nodes))))
                        replay_error=max(replay_error,error)
                        if error>2e-12:raise RuntimeError('NN matrix replay failed')
                        left=point_field(mesh,sampler.nodes,np.array([-.5,0.]));right=point_field(mesh,sampler.nodes,np.array([.5,0.]))
                        replay_left=point_field(mesh,reconstructed,np.array([-.5,0.]));replay_right=point_field(mesh,reconstructed,np.array([.5,0.]))
                        replay_error=max(replay_error,float(np.max(abs(matrix(replay_left)-matrix(left)))),float(np.max(abs(matrix(replay_right)-matrix(right)))))
                        if replay_error>2e-12:raise RuntimeError('NN matrix interpolation replay failed')
                        pair=complex(np.trace(matrix(left)@matrix(right).conj().T)/2)
                        if abs(pair.imag)>1e-12:raise RuntimeError('matrix pair acquired an unexpected imaginary part')
                        record={'nodes':sampler.nodes.copy(),'weights':weights,'kinetic':sampler.total_action(),'matrix_pair':pair.real}
                        if config.record_phase:
                            answer=geometry.adaptive_wz(mesh,sampler.nodes,config.level)
                            if not answer['valid']:raise IntegrationFailure('retained field phase did not converge')
                            if abs(answer['kinetic']-sampler.total_action())>1e-6*(1+answer['kinetic']):
                                raise IntegrationFailure('independent complete-field kinetic check failed')
                            record['phase']=answer['phase'];phase_histories.append(answer['history'])
                        records.append(record)
                    task.advance()
            all_transitions.append(sampler.transitions);all_proposals.append(sampler.proposal_nodes)
            diagnostics.append({'chain':chain,'accepted':sampler.accepted,'proposed':sampler.proposed,
                                'valid_proposals':sampler.proposed,'integration_failures':0,
                                'rejected':sampler.proposed-sampler.accepted,
                                'acceptance':sampler.accepted/sampler.proposed,**action.diagnostics()})
    except BaseException as error:
        failure={'status':'UNRESOLVED','exception_type':type(error).__name__,
                 'completed_records':[len(x) for x in all_records],'elapsed_seconds':time.perf_counter()-started,
                 'protocol_sha256':hashlib.sha256(payload.encode()).hexdigest()}
        (output/'failure.json').write_text(json.dumps(failure,indent=2)+'\n',encoding='utf-8')
        partial={'features':features,'vertices':mesh['vertices'],'faces':mesh['faces']}
        for i,records in enumerate(all_records):
            for name in record_names:
                partial[f'chain_{i}_{name}']=np.array([record[name] for record in records])
        if sampler is not None:
            partial.update(last_valid_nodes=sampler.nodes,face_energy=sampler.face_energy)
            if sampler.last_proposal is not None:partial['last_proposal']=sampler.last_proposal
            (output/'rng_state.json').write_text(json.dumps(sampler.rng.bit_generator.state,indent=2)+'\n',encoding='utf-8')
        np.savez_compressed(output/'raw_partial.npz',**partial)
        raise
    arrays={name:np.array([[record[name] for record in records] for records in all_records])
            for name in record_names}
    transitions=np.asarray(all_transitions)
    arrays.update(features=features,vertices=mesh['vertices'],faces=mesh['faces'],free=free,
        proposal_nodes=np.asarray(all_proposals),proposal_node=transitions[...,0].astype(int),
        proposal_accepted=transitions[...,1].astype(bool),proposal_delta_action=transitions[...,2])
    if not all(np.isfinite(value).all() for value in arrays.values()):raise RuntimeError('nonfinite saved sampler output')
    np.savez_compressed(output/'samples.npz',**arrays)
    summary={'status':'BOUNDED_SAMPLER_RUN_COMPLETED','protocol_sha256':hashlib.sha256(payload.encode()).hexdigest(),
        'samples_sha256':sha(output/'samples.npz'),'diagnostics':diagnostics,
        'matrix_replay_max_abs_error':replay_error,'elapsed_seconds':time.perf_counter()-started,
        'phase_evaluated':config.record_phase,'phase_histories':phase_histories,
        'scope':protocol['scope'],'scientific_comparison_pending':True}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    for name in ('n','level','chains','warmup','samples','seed'):
        parser.add_argument('--'+name,type=int,default=getattr(Config(),name))
    parser.add_argument('--maximum-seconds',type=float,default=240.)
    parser.add_argument('--record-phase',action='store_true')
    args=parser.parse_args()
    config=Config(**{name:getattr(args,name) for name in
        ('n','level','chains','warmup','samples','seed','maximum_seconds','record_phase')})
    from wzw_progress import progress_run
    with progress_run('NN WZW geometric sampler',description='Bounded local Haar Metropolis on CPU') as progress:
        summary=run(config,args.output,progress)
    (args.output/'progress_audit.json').write_text(json.dumps({
        'terminal_session_status':progress.session_status},indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:summary[key] for key in
        ('status','elapsed_seconds','matrix_replay_max_abs_error','diagnostics')},indent=2))


if __name__=='__main__':main()
