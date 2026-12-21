"""Fresh non-Fourier preparation families on pure charged neural readouts.

Gaussian noise is an explicit instrument scenario, not inferred sampling noise.
Public basis operators are supplied. No unknown preparation or target label is
passed to source fitting or source model selection.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys,time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'learning/pure';OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)
DT=torch.float64
ST=np.linspace(-.95,.95,24); SV=np.linspace(-.88,.88,8)+.0031; SE=np.linspace(-1,1,201)+.0000123


def teacher(seed,s):
    rng=np.random.default_rng(seed)
    w=rng.uniform(-4,4,12); b=rng.uniform(-2,2,12)
    v=rng.normal(size=(12,2))/np.sqrt(12)
    constant=.4*rng.normal(size=2)
    return constant+np.tanh(s[:,None]*w+b)@v


def apply(h,beta):return np.einsum('ij,nj->ni',h,beta)
def rrms(p,y):return float(np.linalg.norm(p-y)/np.linalg.norm(y))


class Net(torch.nn.Module):
    def __init__(self,seed):
        super().__init__();torch.manual_seed(seed)
        self.net=torch.nn.Sequential(torch.nn.Linear(1,32),torch.nn.Tanh(),torch.nn.Linear(32,32),torch.nn.Tanh(),torch.nn.Linear(32,2)).to(dtype=DT)
    def forward(self,s):return self.net(s)


def train(h,y,yv,seed):
    scale=float(np.sqrt(np.mean(h*h)))
    hh=torch.tensor(h/scale,dtype=DT);yy=torch.tensor(y/scale,dtype=DT);vv=torch.tensor(yv/scale,dtype=DT)
    st=torch.tensor(ST[:,None],dtype=DT);sv=torch.tensor(SV[:,None],dtype=DT)
    net=Net(seed);opt=torch.optim.Adam(net.parameters(),lr=.01);best=np.inf;history=[]
    for step in range(1,2001):
        opt.zero_grad();pred=net(st)@hh.T;loss=((pred-yy)**2).mean();loss.backward();opt.step()
        if step%25==0:
            with torch.no_grad():val=float(((net(sv)@hh.T-vv)**2).mean())
            history.append([step,float(loss.detach()),val])
            if val<best:best=val;beststep=step;selected={k:v.detach().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(selected)
    with torch.no_grad():estimate=net(torch.tensor(SE[:,None],dtype=DT)).numpy()
    return net,estimate,{'selected_step':beststep,'validation_loss':best,'history':history,'public_operator_scale':scale}


def rbf(s,t,length):return np.exp(-.5*((s[:,None]-t[None,:])/length)**2)


def kernel_fit(h,y,yv):
    def solve(s,labels,length,ridge,test):
        kernel=rbf(s,s,length)
        gram=np.einsum('nm,ij->nimj',kernel,h@h.T).reshape(2*len(s),2*len(s))
        weights=np.linalg.solve(gram+ridge*np.eye(len(gram)),labels.ravel())
        # Cov[ell(test), observed sensor labels].
        beta=np.einsum('tn,ij,nj->ti',rbf(test,s,length),h.T,weights.reshape(len(s),2))
        return beta,weights
    candidates=[]
    for length in [.25,.5,1.,2.]:
        for ridge in [1e-8,1e-4,.01]:
            beta,_=solve(ST,y,length,ridge,SV)
            candidates.append((float(np.mean((apply(h,beta)-yv)**2)),length,ridge))
    score,length,ridge=min(candidates)
    controls=np.r_[ST,SV];observations=np.vstack([y,yv])
    beta,weights=solve(controls,observations,length,ridge,SE)
    return beta,{'selected_length':length,'selected_ridge':ridge,'validation_MSE':score,
                 'all_source_data_refit':True,'candidates':candidates},controls,weights


def run(input_path):
    z=np.load(input_path);xs=z['x']
    mappings=[('A_to_B','source_design','target_design','target_KZ_design',810101)]
    if 'reverse_source_design' in z.files:
        mappings.append(('B_to_A','reverse_source_design','reverse_target_design','reverse_target_KZ_design',810201))
    endpoints=[int(np.flatnonzero(np.isclose(xs,x))[0]) for x in [.1,.4]]
    keep=np.array([i for i,x in enumerate(xs) if .105-1e-12<=x<=.395+1e-12 and not np.isclose(x,.1) and not np.isclose(x,.4)])
    assert len(keep)>=29
    protocol={'utc':datetime.now(timezone.utc).isoformat(),'status':'Frozen before new teacher-family/noise/learner outcomes; public pure basis diagnostics known',
              'input':str(input_path),'input_sha256':hashlib.sha256(input_path.read_bytes()).hexdigest(),
              'directions':[row[0] for row in mappings],'families_per_direction':5,'family_starts':[row[4] for row in mappings],
              'preparations':'Two-component unknown12-unit tanh teacher, uniform hiddenweights[-4,4],biases[-2,2],Gaussian outputweights/sqrt12 plusGaussianconstant; not public linear Fourier coefficients',
              'source_cost':'24controls x2scalarrealreadouts=48fit;8controls x2=16validation;zero unknown target prep observations',
              'geometry_sensors':[.1,.4],'test':'FullCartesian201unseen controls x everystrictinteriorgeometry',
              'noise_fractions':[0.,.01],'noise_definition':'Independent additive Gaussian instrument noise sd=fraction*public operatorRMS; NOT frequency MonteCarlo error',
              'model':'1-32tanh-32tanh-2,Adam.01,2000steps,sourcevalidationevery25;no settingsweep',
              'baselines':'Source RBF kernelridge selected by sourcevalidation12candidates thenall64sourceobservationsrefit; equal-countdirecttargetNN; wrongpreparationmap; zero prior',
              'primary_gate':'All family/direction/noisecases nativeRRMS<10%; aggregate notuniformbound',
              'physics_scope':'Pure coherent charged bra/fixedket and fixedbra/chargedket with explicit rotationprojection and actualradialfield evaluation; fullfrequencymeans from input; suppliedpublic Warddata andsectorweights',
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    path=OUT/'PROTOCOL.json';assert not path.exists(),'Preserve frozen outcomes';path.write_text(json.dumps(protocol,indent=2)+'\n')
    rows=[]
    for direction,skey,tkey,kkey,start in mappings:
        hs=np.asarray(z[skey][endpoints]).real;ht=np.asarray(z[tkey][endpoints]).real
        assert max(abs(z[skey].imag).max(),abs(z[tkey].imag).max())<1e-10
        target=np.asarray(z[tkey][keep]);kz=np.asarray(z[kkey][keep])
        for noise in [0.,.01]:
            for family in range(start,start+5):
                bt,bv,be=(teacher(family,s) for s in [ST,SV,SE])
                rng=np.random.default_rng(family+int(noise*1e6))
                sigma=noise*np.sqrt(np.mean(hs**2)); target_sigma=noise*np.sqrt(np.mean(ht**2))
                y=apply(hs,bt)+rng.normal(scale=sigma,size=(24,2));yv=apply(hs,bv)+rng.normal(scale=sigma,size=(8,2))
                yt=apply(ht,bt)+rng.normal(scale=target_sigma,size=(24,2));ytv=apply(ht,bv)+rng.normal(scale=target_sigma,size=(8,2))
                net,beta,meta=train(hs,y,yv,family+100000)
                direct,direct_beta,dmeta=train(ht,yt,ytv,family+200000)
                kernel,kmeta,kcontrols,kweights=kernel_fit(hs,y,yv)
                native=np.einsum('xj,sj->sx',target,be);prediction=np.einsum('xj,sj->sx',target,beta)
                direct_prediction=np.einsum('xj,sj->sx',target,direct_beta);kernel_prediction=np.einsum('xj,sj->sx',target,kernel)
                kztruth=np.einsum('xj,sj->sx',kz,be)
                wrong=np.einsum('xj,sj->sx',target,beta@np.diag([1.,-1.]))
                folder=OUT/direction/f'noise{noise:g}'/f'family{family}';folder.mkdir(parents=True)
                np.savez_compressed(folder/'selected_models.npz',**{'source_'+k:v.numpy() for k,v in net.state_dict().items()},
                                    **{'target_'+k:v.numpy() for k,v in direct.state_dict().items()})
                np.savez_compressed(folder/'data.npz',s_train=ST,s_validation=SV,s_test=SE,x_test=xs[keep],
                                    source_design=hs,target_sensor_design=ht,target_test_design=target,KZ_test_design=kz,
                                    source_y=y,source_yv=yv,target_y=yt,target_yv=ytv,
                                    true_preparation=be,source_prediction=beta,target_preparation_estimate=direct_beta,
                                    kernel_estimate=kernel,kernel_controls=kcontrols,kernel_weights=kweights,
                                    native_target=native,prediction=prediction,KZ_target=kztruth)
                row={'direction':direction,'family':family,'noise':noise,'native_RRMS':rrms(prediction,native),
                     'prediction_KZ_RRMS':rrms(prediction,kztruth),'physical_native_KZ_RRMS':rrms(native,kztruth),
                     'source_KRR_native_RRMS':rrms(kernel_prediction,native),'equal_total_target_NN_native_RRMS':rrms(direct_prediction,native),
                     'wrong_map_RRMS':rrms(wrong,native),'source_model':meta,'target_model':dmeta,'kernel_model':kmeta,
                     'source_sensor_condition':float(np.linalg.cond(hs)),'target_sensor_condition':float(np.linalg.cond(ht))}
                rows.append(row);(folder/'RESULT.json').write_text(json.dumps(row,indent=2)+'\n')
                print(direction,family,noise,'native',row['native_RRMS'],'KZ',row['prediction_KZ_RRMS'],flush=True)
    summaries=[]
    for direction,*_ in mappings:
        for noise in [0.,.01]:
            selected=[r for r in rows if r['direction']==direction and r['noise']==noise]
            keys=['native_RRMS','prediction_KZ_RRMS','physical_native_KZ_RRMS','source_KRR_native_RRMS','equal_total_target_NN_native_RRMS','wrong_map_RRMS']
            summaries.append({'direction':direction,'noise':noise,**{k:float(np.mean([r[k] for r in selected])) for k in keys},
                              'all_five_native_pass':all(r['native_RRMS']<.1 for r in selected)})
    report={'status':'COMPLETED all fresh pureprobe learning cells retained','protocol':protocol,
            'new_neural_fits':2*len(rows),'all_native_gates_pass':all(r['native_RRMS']<.1 for r in rows),
            'summaries':summaries,'rows':rows}
    (OUT/'RESULTS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summaries,indent=2))


if __name__=='__main__':run(Path(sys.argv[1]).resolve())
