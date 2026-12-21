"""New physical paired-preparation learning task. Controlled simulation only.
All KZ data, pairing, Fourier preparation family and Gaussian prior are public;
only each actual preparation's coefficients are unknown. No finite-neural
charged-correlator or speedup claim. Source acquisition costs counted.
"""
from pathlib import Path
import os,sys,json,hashlib,time,datetime
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np,torch
from probe_kz_unknown_frame import get_systems,transports,tr
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(1)
DT=torch.float64
FREQ=np.array([.7,1.4,2.1]);D=7
NTR=24;NVAL=8
ST=np.linspace(-.95,.95,NTR);SV=np.linspace(-.88,.88,NVAL)+.0031;SE=np.linspace(-1,1,201)+.0000123
# All arrays are fixed before any development outcome.
XT=np.resize(np.array([.16,.28,.62,.78]),NTR);XV=np.resize(np.array([.21,.71]),NVAL);XE=np.linspace(.11,.89,201)
A,B=get_systems();P=np.real_if_close(tr.solve_pairing(A,B)['P']).real;P0=float(tr.u1_factor(.5))*P
UT=transports(A,XT);UV=transports(A,XV);UE=transports(A,XE)
BT=transports(B,XT)@np.linalg.inv(P0);BV=transports(B,XV)@np.linalg.inv(P0);BE=transports(B,XE)@np.linalg.inv(P0)
# source y_i=ell^T U_A e_i = (U_A^T ell)_i
HS=UT.transpose(0,2,1);HSV=UV.transpose(0,2,1);HSE=UE.transpose(0,2,1)
HT=BT;HTV=BV;HTE=BE

def features(s):
 s=np.asarray(s);return np.column_stack([np.ones(len(s)),np.sin(s[:,None]*FREQ),np.cos(s[:,None]*FREQ)])
FT,FV,FE=features(ST),features(SV),features(SE)
PRIOR=np.tile(np.array([.5,.4,.3,.2,.4,.3,.2])[:,None],(1,2)).ravel()**2

def response(H,z):return np.einsum('nij,nj->ni',H,z)
def rms(p,y):return float(np.linalg.norm(p-y)/np.linalg.norm(y))
def observations(coef,H,sfeatures,rng,sigma):
 latent=sfeatures@coef;y=response(H,latent);return y+sigma*rng.normal(size=y.shape),y

def design(H,features):
 return np.einsum('nd,nij->nijd',features,H).transpose(0,1,3,2).reshape(-1,D*2)

def gls(H,Hv,y,yv,sigma):
 X=np.vstack([design(H,FT),design(Hv,FV)]);v=np.concatenate([y.ravel(),yv.ravel()]);precision=np.diag(1/PRIOR)+(X.T@X)/(sigma*sigma);c=np.linalg.solve(precision,X.T@v/(sigma*sigma));return c.reshape(D,2)

class Net(torch.nn.Module):
 def __init__(self,seed):
  super().__init__();torch.manual_seed(seed);self.net=torch.nn.Sequential(torch.nn.Linear(1,32),torch.nn.Tanh(),torch.nn.Linear(32,32),torch.nn.Tanh(),torch.nn.Linear(32,2)).to(dtype=DT)
 def forward(self,s):return self.net(s)

def train(H,Hv,y,yv,seed,epochs=1200):
 start=time.perf_counter();net=Net(seed);opt=torch.optim.Adam(net.parameters(),lr=.01)
 st=torch.tensor(ST[:,None],dtype=DT);sv=torch.tensor(SV[:,None],dtype=DT);h=torch.tensor(H,dtype=DT);hv=torch.tensor(Hv,dtype=DT);yy=torch.tensor(y,dtype=DT);vv=torch.tensor(yv,dtype=DT)
 best=float('inf');selected=None;hist=[]
 for epoch in range(1,epochs+1):
  opt.zero_grad();latent=net(st);pred=torch.einsum('nij,nj->ni',h,latent);loss=((pred-yy)**2).mean();loss.backward();opt.step()
  if epoch%25==0:
   with torch.no_grad():val=float(((torch.einsum('nij,nj->ni',hv,net(sv))-vv)**2).mean())
   hist.append([epoch,float(loss.detach()),val])
   if val<best:best=val;selected={k:v.detach().clone() for k,v in net.state_dict().items()}
 net.load_state_dict(selected)
 with torch.no_grad():z=net(torch.tensor(SE[:,None],dtype=DT)).numpy()
 return net,z,dict(validation_MSE=best,history=hist,wall_seconds=time.perf_counter()-start)

def run_family(family_seed,noise_seed,stage):
 rng=np.random.default_rng(family_seed);coef=rng.normal(size=(D,2))*np.sqrt(PRIOR.reshape(D,2));noise=np.random.default_rng(noise_seed)
 # Absolute homoskedastic source/target instrument noise is prescribed from
 # public prior signal scales, not adapted to any hidden preparation.
 sigS=.02;sigT=.02
 ys,_=observations(coef,HS,FT,noise,sigS);ysv,_=observations(coef,HSV,FV,noise,sigS)
 yt,_=observations(coef,HT,FT,noise,sigT);ytv,_=observations(coef,HTV,FV,noise,sigT)
 true=response(HTE,FE@coef)
 ns,zs,ms=train(HS,HSV,ys,ysv,noise_seed)
 nt,zt,mt=train(HT,HTV,yt,ytv,noise_seed)
 cs=gls(HS,HSV,ys,ysv,sigS);ct=gls(HT,HTV,yt,ytv,sigT)
 # Joint same latent prior, both views; conditional update adds source precision.
 XS=np.vstack([design(HS,FT),design(HSV,FV)]);XTG=np.vstack([design(HT,FT),design(HTV,FV)]);X=np.vstack([XS,XTG]);yall=np.concatenate([ys.ravel(),ysv.ravel(),yt.ravel(),ytv.ravel()]);cj=np.linalg.solve(np.diag(1/PRIOR)+X.T@X/.02**2,X.T@yall/.02**2).reshape(D,2)
 result=dict(stage=stage,family_seed=family_seed,noise_seed=noise_seed,source_training_scalar_observations=48,source_validation_scalar_observations=16,target_observations_for_source_neural_and_GLS=0,equal_total_target_only_training_scalar_observations=48,equal_total_target_only_validation_scalar_observations=16,RRMS=dict(source_neural_duality=rms(response(HTE,zs),true),source_GLS_duality=rms(response(HTE,FE@cs),true),target_only_neural_equal_total=rms(response(HTE,zt),true),target_only_GLS_equal_total=rms(response(HTE,FE@ct),true),joint_GLS_double_total=rms(response(HTE,FE@cj),true),unshared_no_target_prior_mean=1.,wrong_pairing_neural_control=rms(response(transports(B,XE),zs),true)),source_training=ms,target_training=mt)
 out=ROOT/stage/f'family{family_seed}_noise{noise_seed}';out.mkdir(parents=True,exist_ok=True)
 torch.save(ns.state_dict(),out/'source_neural.pt');torch.save(nt.state_dict(),out/'target_neural_equal_total.pt')
 np.savez(out/'data_predictions.npz',source_train=ys,source_validation=ysv,target_train=yt,target_validation=ytv,truth_coefficients=coef,test_truth=true,source_neural_latent=zs,target_neural_latent=zt,source_GLS_coefficients=cs,target_GLS_coefficients=ct,joint_GLS_coefficients=cj,s_train=ST,s_validation=SV,s_test=SE,x_train=XT,x_validation=XV,x_test=XE,P0=P0,source_training_design=HS,source_validation_design=HSV,target_test_design=HTE,public_prior_variances=PRIOR)
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='development':
  rows=[run_family(192001,82101,'development')];(ROOT/'PREPARATION_DEVELOPMENT.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows[0]['RRMS'],indent=2))
 elif mode=='freeze':
  path=ROOT/'PREPARATION_FREEZE.json';assert not path.exists()
  spec=dict(status='FROZEN prospective small confirmation; development known',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),families=[192101,192102,192103,192104,192105],noise_seeds=[82201,82202,82203,82204,82205],task='Unknown nonlinear preparation covector ell(s); d=P0^-1ell; full KZ/P0/public Fourier prior known to all; actual coefficients unknown',field='real physical block-space covector preparation, controlled Gaussian synthetic observation model',neural='tanh32,tanh32,linear2; Adam .01,1200steps, source validation every25 selects; all source validation charged',source_observations=64,target_observations_transferred_methods=0,equal_total_target_only_observations=64,truth='public7Fourier features with unknown Gaussian coefficients, public diagonal prior',primary_rule='source-neural duality RRMS<0.10 in all five new families versus no-target prior RRMS1; no superiority against exact GLS or equal-total native target required/claimed',test='201 new preparation controls and cross ratios .11..89; test responses never used for tuning',scope='paired synthetic preparation operator-completion task, not native finite-neural field samples, not efficiency or neural addedvalue')
  path.write_text(json.dumps(spec,indent=2)+'\n');print('Frozen',spec['source_sha256'])
 elif mode=='confirmation':
  spec=json.loads((ROOT/'PREPARATION_FREEZE.json').read_text());assert spec['source_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
  rows=[]
  for fs,ns in zip(spec['families'],spec['noise_seeds']):
   r=run_family(fs,ns,'confirmation');rows.append(r);print(fs,r['RRMS'],flush=True)
  means={k:float(np.mean([r['RRMS'][k] for r in rows])) for k in rows[0]['RRMS']}
  result=dict(protocol=spec,results=rows,means=means,primary_finite_gate=all(r['RRMS']['source_neural_duality']<.10 for r in rows),claim='learned unknown preparation responses transfer through exact duality to heldout target responses with zero target observations; all source observations counted; exact GLS comparator can be superior; synthetic scope')
  (ROOT/'PREPARATION_CONFIRMATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'means':means,'primary_finite_gate':result['primary_finite_gate']},indent=2))
