"""Train the supplied O9 family on a fixed physical CAR readout, CPU only.

This neutral ambient contraction task is distinct from the earlier charged
KZ-sector block fitting task. No KZ labels or oracle eigenvectors enter training.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import scipy.linalg
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
from direct_wzw_progress import progress_run
OLD=HERE.parents[1]/'phase2b/source/nnwzw/blocks/subspace.py'
spec=importlib.util.spec_from_file_location('frozen_o9',OLD)
frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def features(w,L,normalized=True):
    a=np.asarray(w,dtype=complex)[:,None]**np.arange(L)
    if normalized:a=a/np.linalg.norm(a,axis=1)[:,None]
    return a


def covariance(w,L):
    q=features(w,L)
    return q.T@q.conj()/len(q)


def numpy_projector(b):
    m=b.shape[1];L=m+len(b)
    a=np.zeros((L,L),complex);a[m:,:m]=b;a[:m,m:]=-b.conj().T
    u=scipy.linalg.expm(a)[:,:m]
    return u@u.conj().T


def canonical_b(p,m):
    # Invert the Grassmann exponential using the CURRENT projector only.
    _,q=np.linalg.eigh((p+p.conj().T)/2);q=q[:,-m:]
    u,cosine,vh=np.linalg.svd(q[:m],full_matrices=False)
    angle=np.arccos(np.clip(cosine,0.,1.));sine=np.sin(angle)
    ratio=np.ones_like(angle);np.divide(angle,sine,out=ratio,where=sine>1e-12)
    return (q[m:]@vh.conj().T*ratio)@u.conj().T


def rechart(net):
    before=net().detach().numpy();bnew=canonical_b(before,net.m)
    with torch.no_grad():
        old=net.b_matrix().detach().numpy()
        if net.direct:
            net.coordinates.copy_(torch.tensor(np.stack([bnew.real,bnew.imag]),dtype=torch.float64,device='cpu'))
        else:
            delta=bnew-old
            net.b2.add_(torch.tensor(np.concatenate([delta.real.ravel(),delta.imag.ravel()]),dtype=torch.float64,device='cpu'))
    error=float(np.linalg.norm(before-net().detach().numpy()))
    if error>1e-10:raise ArithmeticError('Chart conversion changed physical projector')
    return error


class O9(nn.Module):
    def __init__(self,L,m,hidden,seed,direct=False):
        super().__init__();self.L=L;self.m=m;self.direct=direct
        ref=frozen.FeatureNetwork(L,m,hidden,seed)
        if direct:
            b=ref.b_matrix();self.coordinates=nn.Parameter(torch.tensor(np.stack([b.real,b.imag]),dtype=torch.float64,device='cpu'))
        else:
            for name in ['w1','b1','w2','b2']:
                self.register_parameter(name,nn.Parameter(torch.tensor(getattr(ref,name),dtype=torch.float64,device='cpu')))
            self.register_buffer('latent',torch.tensor(ref.x_in,dtype=torch.float64,device='cpu'))

    def b_matrix(self):
        if self.direct:return torch.complex(self.coordinates[0],self.coordinates[1])
        z=torch.tanh(self.latent@self.w1+self.b1)@self.w2+self.b2
        half=z.numel()//2
        return torch.complex(z[:half],z[half:]).reshape(self.L-self.m,self.m)

    def forward(self):
        b=self.b_matrix();zero=torch.zeros((self.m,self.m),dtype=torch.complex128,device='cpu')
        zero2=torch.zeros((self.L-self.m,self.L-self.m),dtype=torch.complex128,device='cpu')
        a=torch.cat([torch.cat([zero,-b.mH],dim=1),torch.cat([b,zero2],dim=1)],dim=0)
        q=torch.linalg.matrix_exp(a)[:,:self.m]
        return q@q.mH


def objective(p,c):return torch.real(torch.trace(c)-torch.trace(p@c))


def oracle(c,m):
    vals,v=np.linalg.eigh(c);u=v[:,-m:]
    p=u@u.conj().T
    return p,float(np.trace((np.eye(len(c))-p)@c).real),float(vals[-m]-vals[-m-1]),vals[::-1]


def recovery(p,c,m):
    ideal,loss,gap,eigen=oracle(c,m)
    risk=float(np.trace((np.eye(len(p))-p)@c).real)
    distance=float(np.linalg.norm(p-ideal)/np.sqrt(2*m))
    return {'loss':risk,'oracle_loss':loss,'relative_excess':(risk-loss)/max(loss,1e-15),
            'spectral_gap':gap,'normalized_projector_error':distance,
            'gap_bound_rhs':float(gap*np.linalg.norm(p-ideal)**2/2),
            'idempotence':float(np.linalg.norm(p@p-p)),'hermiticity':float(np.linalg.norm(p-p.conj().T)),
            'eigenvalues':eigen.tolist()}


def physical_metrics(p,w,seed=401):
    L=len(p);q=features(w,L);a=features(w,L,False)
    truth=q.conj()@q.T;pred=q.conj()@p@q.T
    raw=a.conj()@a.T;rawpred=a.conj()@p@a.T
    omitted=np.maximum(0.,1-np.diag(pred).real)
    error=truth-pred
    bound=np.outer(omitted,omitted)
    rng=np.random.default_rng(seed);pairs=rng.integers(0,len(w),size=(128,2))
    ds=[];dsp=[]
    for pair in pairs:
        ds.append(np.linalg.det(truth[np.ix_(pair,pair)]))
        dsp.append(np.linalg.det(pred[np.ix_(pair,pair)]))
    ds=np.array(ds);dsp=np.array(dsp)
    mixed=[];mixedp=[]
    for quad in rng.integers(0,len(w),size=(128,4)):
        mixed.append(np.linalg.det(truth[np.ix_(quad[:2],quad[2:])]))
        mixedp.append(np.linalg.det(pred[np.ix_(quad[:2],quad[2:])]))
    mixed=np.array(mixed);mixedp=np.array(mixedp)
    # The radial-reflection relation gives actual chiral contractions, not a
    # declaration that the Hermitian kernel is itself a chiral covariance.
    reflected=np.conj(np.asarray(w))[:,None]
    return {'missing_norm_mean':float(omitted.mean()),
            'kernel_relative_error':float(np.linalg.norm(error)/np.linalg.norm(truth)),
            'raw_kernel_relative_error':float(np.linalg.norm(raw-rawpred)/np.linalg.norm(raw)),
            'chiral_reflected_relative_error':float(np.linalg.norm(reflected*(raw-rawpred))/np.linalg.norm(reflected*raw)),
            'wick_four_relative_error':float(np.linalg.norm(ds-dsp)/max(np.linalg.norm(ds),1e-300)),
            'wick_four_mixed_relative_error':float(np.linalg.norm(mixed-mixedp)/max(np.linalg.norm(mixed),1e-300)),
            'max_kernel_bound_violation':float(np.max(np.abs(error)**2-bound)),
            'kernel_RMS':float(np.linalg.norm(error)/len(w)),
            'four_point_sector':'neutral same-species two-fermion/two-antifermion vacuum determinant'}


def fit(c,L,m,hidden,seed,direct,opt,run):
    net=O9(L,m,hidden,seed,direct);ct=torch.tensor(c,dtype=torch.complex128,device='cpu')
    initial=net().detach().numpy();history=[];steps=opt['adam_steps'];chart_errors=[]
    if opt.get('rechart',False):chart_errors.append(rechart(net))
    adam=torch.optim.Adam(net.parameters(),lr=opt['adam_lr'])
    start=time.monotonic()
    with run.task('Adam optimization',total=steps,unit='steps',local=False) as task:
        for step in range(steps):
            adam.zero_grad(set_to_none=True);loss=objective(net(),ct)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training objective')
            loss.backward();adam.step()
            if step%50==0 or step==steps-1:history.append({'phase':'adam','step':step+1,'loss':float(loss.detach())})
            task.advance()
    evaluations=0
    for block in range(opt.get('lbfgs_blocks',1)):
        if opt.get('rechart',False):chart_errors.append(rechart(net))
        lb=torch.optim.LBFGS(net.parameters(),lr=1.,max_iter=opt['lbfgs_maxiter'],max_eval=opt['lbfgs_maxeval'],
                             history_size=opt['lbfgs_history'],tolerance_grad=opt['tolerance_grad'],
                             tolerance_change=opt['tolerance_change'],line_search_fn=opt['line_search'])
        with run.task('Quasi-Newton refinement',total=None,unit='evaluations',local=False) as task:
            def closure():
                nonlocal evaluations
                lb.zero_grad(set_to_none=True);loss=objective(net(),ct);loss.backward()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite refinement objective')
                evaluations+=1
                if evaluations%20==0:history.append({'phase':'lbfgs','step':evaluations,'loss':float(loss.detach())})
                task.advance();return loss
            lb.step(closure)
    parameter_only=recovery(net().detach().numpy(),c,m)
    geometric_steps=0;geometric_updates=[]
    if opt.get('grassmann_steps',0):
        # Retraction of the physical loss gradient, with no target eigenspace.
        p=net().detach().numpy();_,v=np.linalg.eigh(p);q=v[:,-m:]
        with run.task('Physical gradient refinement',total=None,unit='steps',local=False) as task:
            for step in range(opt['grassmann_steps']):
                tangent=c@q-q@(q.conj().T@c@q)
                if np.linalg.norm(tangent)<opt['grassmann_tolerance']:break
                q=np.linalg.qr(q+opt['grassmann_lr']*tangent)[0]
                geometric_steps+=1;task.advance()
                if (step+1)%1000==0:
                    geometric_updates.append({'step':step+1,'loss':float(np.trace(c).real-np.trace(q.conj().T@c@q).real)})
        target=q@q.conj().T;bnew=canonical_b(target,m)
        with torch.no_grad():
            if direct:net.coordinates.copy_(torch.tensor(np.stack([bnew.real,bnew.imag]),dtype=torch.float64,device='cpu'))
            else:
                delta=bnew-net.b_matrix().detach().numpy()
                net.b2.add_(torch.tensor(np.concatenate([delta.real.ravel(),delta.imag.ravel()]),dtype=torch.float64,device='cpu'))
        reconstruction=float(np.linalg.norm(net().detach().numpy()-target))
        if reconstruction>1e-10:raise ArithmeticError('Physical gradient lift changed the intended projector')
        chart_errors.append(reconstruction)
    final=net().detach().numpy()
    return final,{'seed':seed,'model':'direct_B' if direct else 'O9_MLP','seconds':time.monotonic()-start,
                  'parameter_count':sum(p.numel() for p in net.parameters()),'lbfgs_evaluations':evaluations,
                  'initial_loss':float(np.trace((np.eye(L)-initial)@c).real),
                  'projector_movement':float(np.linalg.norm(final-initial)),
                  'history':history,'parameter_only':parameter_only,'geometric_steps':geometric_steps,'geometric_history':geometric_updates,'chart_projector_deviations':chart_errors,
                  'parameter_state':{n:v.detach().numpy().tolist() for n,v in net.state_dict().items()},
                  'final_b_real':net.b_matrix().detach().numpy().real.tolist(),
                  'final_b_imag':net.b_matrix().detach().numpy().imag.tolist()}


def plot(rows,output):
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for model in ['O9_MLP','direct_B','Hardy']:
        data=[v for v in rows if v['model']==model and v['task']=='real_axis']
        for i,axis in enumerate(ax):
            key='normalized_projector_error' if i==0 else 'missing_norm_mean'
            values=[v['train'][key] if i==0 else v['heldout'][key] for v in data]
            axis.scatter([v['fold']+1 for v in data],np.maximum(values,1e-16),label=model,alpha=.7)
    ax[0].set(xlabel='Held-out interval',ylabel='Projector distance to training optimum',yscale='log')
    ax[1].set(xlabel='Held-out interval',ylabel='Physical one-particle loss',yscale='log')
    for a in ax:a.legend();a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'o9_recovery.png',dpi=170);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--protocol',type=Path,default=HERE/'protocol.json');ap.add_argument('--smoke',action='store_true');ap.add_argument('--pilot',action='store_true');ap.add_argument('--require-connected',action='store_true')
    args=ap.parse_args()
    if args.output.exists():ap.error('Use a new output directory')
    args.output.mkdir(parents=True)
    (args.output/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg=json.loads(args.protocol.read_text())
    (args.output/'protocol_snapshot.json').write_bytes(args.protocol.read_bytes())
    handpath=HERE.parents[1]/'phase2b/source/campaigns/phase2_test1_common_observable_v1/TEST2_HANDOFF.json'
    assert sha(handpath)==cfg['handoff_sha256']
    hand=json.loads(handpath.read_text());x=np.array(hand['cross_ratio_grid']);mid=.1025+.005*np.arange(160)
    L=cfg['L'];m=cfg['rank'];opt=dict(cfg['optimizer']);seeds=cfg['seeds']
    splits=[]
    for i,(lo,hi) in enumerate(hand['contiguous_blocks']):
        mask=(x>=lo)&((x<hi) if i<4 else (x<=hi));test=x[mask];train=x[~mask]
        midpoint=mid[(mid>=lo)&(mid<hi)]
        splits.append(('real_axis',i,train,test,midpoint))
    phases=np.exp(2j*np.pi*np.arange(32)/32)
    angular=(x[:,None]*phases).ravel()
    # Same physical input radius range, now with exact discrete angular averaging.
    splits.append(('angular',0,angular,(mid[:,None]*phases).ravel(),(mid[:,None]*phases).ravel()))
    if args.smoke:
        seeds=seeds[:1];splits=splits[:1];opt.update(adam_steps=100,lbfgs_maxiter=100,lbfgs_maxeval=160)
    if args.pilot:seeds=seeds[:1];splits=splits[:1]
    rows=[];arrays={}
    with progress_run('Phase 2c O9 physical training','CPU finite CAR contraction and independent held-out tests',require_connected=args.require_connected) as run:
        with run.task('Training comparisons',total=len(splits)*len(seeds)*2,unit='models') as task:
            for name,fi,train,test,midpoint in splits:
                c=covariance(train,L);pstar,_,_,_=oracle(c,m)
                # Bound matrix sizes while retaining the fixed angular input law.
                test_eval=test if name=='real_axis' else test.reshape(-1,32)[::8,:].ravel()
                mid_eval=midpoint if name=='real_axis' else midpoint.reshape(-1,32)[::8,:].ravel()
                common={'task':name,'fold':fi}
                for baseline,pb in [('Hardy',np.diag([1.]*m+[0.]*(L-m))),('oracle',pstar)]:
                    rows.append({**common,'model':baseline,'train':recovery(pb,c,m),
                                 'heldout':physical_metrics(pb,test_eval),'midpoint':physical_metrics(pb,mid_eval)})
                arrays[f'{name}_{fi}_C']=c;arrays[f'{name}_{fi}_oracle']=pstar
                for seed in seeds:
                    for direct in [False,True]:
                        p,info=fit(c,L,m,cfg['hidden'],seed,direct,opt,run)
                        rec=recovery(p,c,m)
                        success=bool(rec['normalized_projector_error']<=.01 and rec['relative_excess']<=.05 and rec['idempotence']<=1e-10)
                        # A real-axis-trained projector need not work at other angles.
                        angular_challenge=(x[::8,None]*phases[None,:]).ravel()
                        rot=np.diag(np.exp(1j*.47*np.arange(L)))
                        row={**common,**info,'train':rec,'success':success,
                             'heldout':physical_metrics(p,test_eval),'midpoint':physical_metrics(p,mid_eval),
                             'angular_challenge':physical_metrics(p,angular_challenge),
                             'rotation_covariance_defect':float(np.linalg.norm(rot@p@rot.conj().T-p)/np.sqrt(2*m))}
                        rows.append(row);arrays[f'{name}_{fi}_{seed}_{info["model"]}']=p
                        save(args.output/'checkpoint.json',{'completed_models':sum('seed' in v for v in rows),'rows':rows})
                        task.advance()
        connected=run.connected
    full=features(x,L,False);raw=full.conj()@full.T;continuum=1/(1-x[:,None]*x[None,:])
    summary={'protocol_sha256':sha(args.protocol),'source_sha256':sha(__file__),
             'frozen_O9_source_sha256':sha(OLD),'cpu_only':True,'python':platform.python_version(),
             'torch_version':torch.__version__,'actual_optimizer':opt,'smoke':args.smoke,'pilot':args.pilot,'rows':rows,
             'full_L_vs_infinite_kernel_relative_error':float(np.linalg.norm(raw-continuum)/np.linalg.norm(continuum)),
             'max_full_L_diagonal_relative_error':float(np.max(np.abs(np.diag(raw-continuum)/np.diag(continuum)))),
             'relay':{'connected_during_run':connected,'flush_confirmed':run.flush_ok,'viewer_display_confirmed':False}}
    save(args.output/'results.json',summary);np.savez_compressed(args.output/'arrays.npz',**arrays)
    plot(rows,args.output)
    print(json.dumps({'models':sum('seed' in v for v in rows),'successes':sum(v.get('success',False) for v in rows),
                      'records':[{'task':v['task'],'fold':v['fold'],'model':v['model'],'seed':v.get('seed'),
                                  'distance':v['train']['normalized_projector_error'],'relative_excess':v['train']['relative_excess']} for v in rows]},indent=2))


if __name__=='__main__':main()
