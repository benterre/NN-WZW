"""Learn actual coefficients of explicit charge-minus-six neural polynomials.
The target is an independently contracted transposed neural array, not KZ.
"""
from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,hashlib,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'construction'),str(ROOT/'identification')]
import finite_probe as F
import native_channel_duality as T
torch.set_num_threads(1)
DT=torch.float64
OUT=ROOT/'learning';OUT.mkdir(exist_ok=True)
S_T=np.linspace(-.95,.95,24);S_V=np.linspace(-.88,.88,8)+.0031;S_E=np.linspace(-1,1,201)+.0000123
FREQ=np.array([.7,1.4,2.1])
STD=np.array([.5,.4,.3,.2,.4,.3,.2])[:,None]

def phi(s):
    s=np.asarray(s)
    return np.column_stack([np.ones(len(s)),np.sin(s[:,None]*FREQ),np.cos(s[:,None]*FREQ)])

def response_geometry(x):return [0.,float(x),1.,1.6+.2j]

def native_design(s,base,width=64,xs=None,target=False):
    if xs is None:xs=np.resize([.17,.33,.57,.79],len(s))
    matrices=[];ids=[]
    for i,x in enumerate(xs):
        seed=base+i;pool=F.sample_frequencies(width,seed)
        # Independent target contraction; no reconstruction from source scores.
        m=T.target_response(pool,response_geometry(x)) if target else F.response_matrix(pool,response_geometry(x)).T
        matrices.append(m);ids.append(seed)
    return np.array(matrices),np.array(ids)

def real_design(m):return np.concatenate([m.real,m.imag],axis=1)
def apply(m,z):return np.einsum('nij,nj->ni',m,z)
def rrms(p,y):return float(np.linalg.norm(p-y)/np.linalg.norm(y))

class Net(torch.nn.Module):
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed)
        self.net=torch.nn.Sequential(torch.nn.Linear(1,32),torch.nn.Tanh(),torch.nn.Linear(32,32),torch.nn.Tanh(),torch.nn.Linear(32,2)).to(dtype=DT)
    def forward(self,s):return self.net(s)

def train(s,sv,m,mv,y,yv,seed):
    # Interface receives permitted native source responses only.
    scale=float(np.sqrt(np.mean(abs(m)**2)))
    h=torch.tensor(real_design(m)/scale,dtype=DT);hv=torch.tensor(real_design(mv)/scale,dtype=DT)
    yy=torch.tensor(np.concatenate([y.real,y.imag],axis=1)/scale,dtype=DT)
    vv=torch.tensor(np.concatenate([yv.real,yv.imag],axis=1)/scale,dtype=DT)
    st=torch.tensor(s[:,None],dtype=DT);svt=torch.tensor(sv[:,None],dtype=DT)
    net=Net(seed);opt=torch.optim.Adam(net.parameters(),lr=.01);best=np.inf;selected=None;history=[]
    for step in range(1,2001):
        opt.zero_grad();pred=torch.einsum('nij,nj->ni',h,net(st));loss=((pred-yy)**2).mean();loss.backward();opt.step()
        if step%25==0:
            with torch.no_grad():val=float(((torch.einsum('nij,nj->ni',hv,net(svt))-vv)**2).mean())
            history.append([step,float(loss.detach()),val])
            if val<best:best=val;selected={k:v.detach().clone() for k,v in net.state_dict().items()};beststep=step
    net.load_state_dict(selected)
    with torch.no_grad():estimate=net(torch.tensor(S_E[:,None],dtype=DT)).numpy()
    return net,estimate,{'selected_step':beststep,'source_validation_loss':best,'public_global_design_scale':scale,'history':history}

def exact_source_fit(m,mv,y,yv):
    design=np.vstack([np.einsum('ni,njk->njik',phi(S_T),m).reshape(-1,14),
                      np.einsum('ni,njk->njik',phi(S_V),mv).reshape(-1,14)])
    labels=np.concatenate([y.ravel(),yv.ravel()])
    return np.linalg.lstsq(np.vstack([design.real,design.imag]),np.concatenate([labels.real,labels.imag]),rcond=1e-12)[0].reshape(7,2)

def run_family(family,base,stage):
    started=time.perf_counter();coef=np.random.default_rng(family).normal(size=(7,2))*STD
    m,seeds=native_design(S_T,base);mv,vseeds=native_design(S_V,base+1000,xs=np.resize([.24,.69],len(S_V)))
    y=apply(m,phi(S_T)@coef);yv=apply(mv,phi(S_V)@coef)
    model,beta,history=train(S_T,S_V,m,mv,y,yv,family+100000)
    fitted=exact_source_fit(m,mv,y,yv);beta_ls=phi(S_E)@fitted
    out=OUT/stage/f'family{family}';out.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),out/'source_model.pt')
    np.savez(out/'source_data_and_state.npz',s_train=S_T,s_validation=S_V,s_test=S_E,
             source_design=m,source_validation_design=mv,source_observations=y,source_validation_observations=yv,
             source_frequency_seeds=seeds,validation_frequency_seeds=vseeds,source_beta_prediction=beta,
             source_LS_coefficients=fitted,hidden_preparation_coefficients=coef)
    # No target response or hidden preparation coefficients enter train().
    rows=[]
    for width in [4,16,64,256]:
        all_p=[];all_y=[];all_ls=[];all_bad=[];conditions=[]
        for repeat in range(3):
            xs=np.linspace(.11,.89,len(S_E));mt,tseeds=native_design(S_E,base+20000+width*1000+repeat*10000,width,xs,target=True)
            true_beta=-((phi(S_E)@coef)@T.SWAP.T)
            pred=apply(mt,-beta@T.SWAP.T);truth=apply(mt,true_beta);ls=apply(mt,-beta_ls@T.SWAP.T)
            wrong=apply(mt,beta)
            all_p.append(pred);all_y.append(truth);all_ls.append(ls);all_bad.append(wrong)
            conditions.extend(np.linalg.cond(mt).tolist())
            np.savez(out/f'target_L{width}_rep{repeat}.npz',target_design=mt,target_frequency_seeds=tseeds,x=xs,
                     native_target_truth=truth,source_transferred_prediction=pred,source_LS_prediction=ls,wrong_bridge_prediction=wrong)
        row={'L':width,'neural_target_RRMS':rrms(np.array(all_p),np.array(all_y)),
             'exact_source_LS_target_RRMS':rrms(np.array(all_ls),np.array(all_y)),
             'wrong_bridge_target_RRMS':rrms(np.array(all_bad),np.array(all_y)),
             'min_target_design_condition':float(min(conditions)),'max_target_design_condition':float(max(conditions)),
             'heldout_frequency_pools':3*len(S_E),'primary_target_pairs_per_pool_design':len(S_E)}
        rows.append(row)
    result={'family':family,'stage':stage,'source_width':64,'source_fit_real_observations':96,
            'source_validation_real_observations':32,'target_observations_used_in_fit_or_selection':0,
            'model':history,'width_scores':rows,'wall_seconds':time.perf_counter()-started,
            'scope':'Actual unwhitened charge-balanced finite-neural parent amplitudes; not KZ block identification; no added Gaussian observation noise'}
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(family,[(x['L'],round(x['neural_target_RRMS'],5)) for x in rows],flush=True)
    return result

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='development':
        r=run_family(410001,610000,'development');(OUT/'DEVELOPMENT.json').write_text(json.dumps(r,indent=2)+'\n')
    elif mode=='freeze':
        path=OUT/'FROZEN_PROTOCOL.json';assert not path.exists()
        protocol={'utc':datetime.now(timezone.utc).isoformat(),'status':'Prospective native finite-neural learning test; development outcomes known',
                  'families':[410101,410102,410103,410104,410105],'frequency_bases':[710000,810000,910000,1010000,1110000],
                  'source_width':64,'test_widths':[4,16,64,256],'three_frequency_repeats_per_width':True,
                  'model':'tanh32,tanh32,linear2;Adam.01;2000steps;sourcevalidationevery25',
                  'source_data':'24controls x2complexamplitudes=96realfit;8controls x2complex=32realvalidation;allcharged',
                  'target_data':'zero for fitting/selection; independenttargetarraycontractedonlyaftersourceselection',
                  'physics':'actual finitefeaturelawalpha.5,p∈[.2,3],eps.3;fixedtwo-modeB+/-charge-6probes;noempiricalinverseorKZlayer',
                  'primary_rule':'neural native-target RRMS<.10 in every frozen family/width; no skippingpoorlyconditionedpools',
                  'baselines':'exactsourceleast-squaresinpublic7Fourierfamily;normpreservingwrongbridge;no-sourcepriorzeroRRMS1',
                  'scope':'finite-neural nativechargedparentchanneltransfer, not individualWZWblocks or neural/totaldataadvantage',
                  'dependencies':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'construction/finite_probe.py',ROOT/'identification/native_channel_duality.py']}}
        path.write_text(json.dumps(protocol,indent=2)+'\n');print('Frozen')
    elif mode=='confirmation':
        protocol=json.loads((OUT/'FROZEN_PROTOCOL.json').read_text())
        for name,h in protocol['dependencies'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
        results=[run_family(f,b,'confirmation') for f,b in zip(protocol['families'],protocol['frequency_bases'])]
        means={str(L):float(np.mean([r['width_scores'][i]['neural_target_RRMS'] for r in results])) for i,L in enumerate([4,16,64,256])}
        report={'status':'COMPLETED','protocol':protocol,'results':results,'mean_target_RRMS_by_width':means,
                'all_family_width_cells_pass':all(x['neural_target_RRMS']<.10 for r in results for x in r['width_scores'])}
        (OUT/'CONFIRMATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(means,indent=2))
