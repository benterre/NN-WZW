"""Development-only feasibility probe: unknown linked boundary frames.
No target-only data are withheld by pretending known KZ operators are unknown.
All methods know KZ and P; an unknown frame S is learned from noisy observations.
This is probe-frame calibration, not finite-neural conformal-block identification.
"""
from pathlib import Path
import os,sys,json,hashlib,time
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parent
OLD=(Path(__file__).resolve().parent / '../../../section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104/inputs/NNWZW_Section5_Remediation_20261104/original/cbf98f4')
sys.path.insert(0,str(OLD))
from nnwzw.blocks import kz,transport as tr

def meanerr(pred,truth):return float(np.linalg.norm(pred-truth)/np.linalg.norm(truth))
def get_systems():
 a=kz.kz_system([kz.su2_generators(1)]*2+[kz.su2_generators(2)]*2,[2,2,3,3],5.)
 b=kz.kz_system([kz.su3_generators(False)]*2+[kz.su3_generators(True)]*2,[3,3,3,3],5.)
 return a,b

def transports(sys,x):
 x=np.asarray(x);d=sys['dimension'];result=np.empty((len(x),d,d),complex)
 for mask,endpoint in [(x<.5,float(x.min())),(x>=.5,float(x.max()))]:
  if not mask.any():continue
  s=solve_ivp(lambda t,y:(kz.connection(sys)(t)@y.reshape(d,d)).ravel(),(.5,endpoint),np.eye(d,dtype=complex).ravel(),rtol=2e-12,atol=2e-13,dense_output=True,method='DOP853')
  assert s.success
  result[mask]=s.sol(x[mask]).T.reshape(-1,d,d)
 assert abs(result.imag).max()<1e-10
 return result.real

def fit_frame(u,y):
 return np.linalg.lstsq(np.concatenate(list(u),axis=0),np.concatenate(list(y),axis=0),rcond=None)[0]

def main():
 started=time.perf_counter();a,b=get_systems();pair=tr.solve_pairing(a,b);P=np.real_if_close(pair['P']).real;Pinv=np.linalg.inv(P)
 train=np.linspace(.13,.87,32);test=np.linspace(.1,.9,161)
 ua=transports(a,train);ub=transports(b,train);vat=transports(a,test);vbt=transports(b,test)
 f=np.array(tr.u1_factor(test));f0=float(tr.u1_factor(.5))
 invariant=np.einsum('nji,jk,nkl->nil',vat,P,vbt)*f[:,None,None]
 residual=float(abs(invariant-f0*P).max());assert residual<1e-10
 exact_reconstruct=np.stack([f0/fi*Pinv@np.linalg.inv(A).T@P for A,fi in zip(vat,f)])
 assert abs(exact_reconstruct-vbt).max()<1e-10
 # Explicitly development/exploratory; grid selected before any noisy outcome.
 # 20 independent unknown frames, same noise draws reused in paired arms.
 rows=[]
 for seed in range(20):
  rng=np.random.default_rng(71300+seed);S=np.eye(2)+.3*rng.normal(size=(2,2))
  # fixed structural safeguard independent of results, no rejection/resampling
  _,sv,_=np.linalg.svd(S)
  if sv.min()<.2: S=S+.5*np.eye(2)
  T=Pinv@np.linalg.inv(S).T@P
  ya=ua@S;yb=ub@T;truth=vbt@T
  noisea=rng.normal(size=ya.shape);noiseb=rng.normal(size=yb.shape)
  sa=.02*float(np.linalg.norm(ya)/np.sqrt(ya.size));sb=.02*float(np.linalg.norm(yb)/np.sqrt(yb.size))
  for ns in [1,4,16]:
   ids=np.round(np.linspace(0,31,ns)).astype(int);obsA=ya[ids]+sa*noisea[ids];Sfit=fit_frame(ua[ids],obsA);Tplugin=Pinv@np.linalg.inv(Sfit).T@P;plugin=vbt@Tplugin
   for nt in [0,1,4,16]:
    idt=np.round(np.linspace(0,31,nt)).astype(int) if nt else np.array([],int)
    obsB=yb[idt]+sb*noiseb[idt]
    # Prior mean I is explicit zero-target baseline; source-only unconstrained
    # paired model cannot identify T from source, because it has separate states.
    Tfit=fit_frame(ub[idt],obsB) if nt else np.eye(2)
    if nt:
     def residualz(z):
      s=z.reshape(2,2);t=Pinv@np.linalg.inv(s).T@P
      return np.concatenate([((ua[ids]@s-obsA)/sa).ravel(),((ub[idt]@t-obsB)/sb).ravel()])
     opt=least_squares(residualz,Sfit.ravel(),max_nfev=200,ftol=1e-11,xtol=1e-11,gtol=1e-11)
     Tjoint=Pinv@np.linalg.inv(opt.x.reshape(2,2)).T@P
    else:Tjoint=Tplugin
    row=dict(seed=seed,n_source_snapshots=ns,n_target_snapshots=nt,source_condition=float(np.linalg.cond(S)),target_only_KZ_RRMS=meanerr(vbt@Tfit,truth),duality_plugin_RRMS=meanerr(plugin,truth),joint_KZ_duality_RRMS=meanerr(vbt@Tjoint,truth),target_oracle_RRMS=meanerr(vbt@T,truth))
    rows.append(row)
 summary=[]
 for ns in [1,4,16]:
  for nt in [0,1,4,16]:
   rr=[r for r in rows if r['n_source_snapshots']==ns and r['n_target_snapshots']==nt]
   summary.append(dict(n_source_snapshots=ns,n_target_snapshots=nt,means={key:float(np.mean([r[key] for r in rr])) for key in ['target_only_KZ_RRMS','duality_plugin_RRMS','joint_KZ_duality_RRMS']},fraction_joint_better_than_target_only=float(np.mean([r['joint_KZ_duality_RRMS']<r['target_only_KZ_RRMS'] for r in rr]))))
 result=dict(status='DEVELOPMENT FEASIBILITY ONLY; not confirmatory publication evidence',interpretation='Unknown linked GL(2) boundary/probe frames; full KZ and exact pairing public. No neural model trained. This validates a possible data-bearing state-calibration task, not extra information in a supplied label map.',protocol=dict(seeds=list(range(71300,71320)),source_budgets=[1,4,16],target_budgets=[0,1,4,16],noise='independent Gaussian 2% RMS per matrix entry',observation_unit='complete 2x2 matrix snapshot; four scalar observations',test_domain=[.1,.9],training_domain=[.13,.87],n_test_nodes=161),pairing_residual=residual,reconstruction_max=float(abs(exact_reconstruct-vbt).max()),summary=summary,rows=rows,source_metadata_sha256=hashlib.sha256((OLD/'nnwzw/blocks/transport.py').read_bytes()).hexdigest(),wall_seconds=time.perf_counter()-started)
 (ROOT/'UNKNOWN_FRAME_PROBE.json').write_text(json.dumps(result,indent=2)+'\n')
 np.savez(ROOT/'KZ_TRANSPORTS.npz',x_train=train,x_test=test,A_train=ua,B_train=ub,A_test=vat,B_test=vbt,P=P)
 print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
