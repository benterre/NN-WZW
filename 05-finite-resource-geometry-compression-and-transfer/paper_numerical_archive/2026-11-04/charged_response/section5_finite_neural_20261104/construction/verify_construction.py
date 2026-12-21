"""Construction checks and fresh finite-width probe rank study, no learning/KZ."""
from pathlib import Path
import datetime,hashlib,json,itertools,time
import numpy as np
from scipy.linalg import qr
import finite_probe as F

ROOT=Path(__file__).resolve().parent
PROTOCOL=ROOT/'CONSTRUCTION_FREEZE.json'
spec={
 'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'scope':'Actual Fourier--Berezin degree6negativeprobes,externalpositivecharges1,1,2,2; unwhitened finite-L ensemble',
 'source_sha256':hashlib.sha256((ROOT/'finite_probe.py').read_bytes()).hexdigest(),
 'widths':[1,2,4,8,16,32,64],
 'new_pool_seeds_per_width':list(range(971010,971026)),
 'ensemble_widths':[1,4,16,64],
 'ensemble_pools_per_width':512,
 'ensemble_seed_rule':'981000+10000L+replicate',
 'feature_law':'alpha=.5,radialdensity proportionalexp(-.3p),p in[.2,3],uniformangle; fixed2stageBerezinthenfrequencyaverage',
 'y0':[F.FROZEN_Y0.real,F.FROZEN_Y0.imag],
 'y1':[F.FROZEN_Y1.real,F.FROZEN_Y1.imag],
 'external_z':[[.12,.06],[.34,.14],[.62,-.08],[.89,.19]],
 'external_basis_indices':F.FROZEN_EXTERNAL_INDICES,
 'development':'BasisindiceschosenfromL16seed123rankfixture; allnewpoolsnotseenbeforefreeze',
 'rank_rule':'Reportallcomplex2x2singularvalues/conditions; noresamplingoroutcomeconditioning',
 'frequency_adaptive_probe_coefficients':False,'uses_KZ_outputs':False,
}
if PROTOCOL.exists():
 old=json.loads(PROTOCOL.read_text());assert old['source_sha256']==spec['source_sha256'];spec=old
else:PROTOCOL.write_text(json.dumps(spec,indent=2)+'\n')

def generators(n):
 out=[]
 for i in range(n):
  for j in range(i+1,n):
   a=np.zeros((n,n),complex);a[i,j]=a[j,i]=.5;out.append(a)
   a=np.zeros((n,n),complex);a[i,j]=-.5j;a[j,i]=.5j;out.append(a)
 for k in range(1,n):
  a=np.zeros((n,n),complex);a[np.arange(k),np.arange(k)]=1;a[k,k]=-k
  out.append(a/np.sqrt(2*k*(k+1)))
 return out

def lie_action(coefficients,keys,generator):
 output={}
 for key,coefficient in zip(keys,coefficients):
  if abs(coefficient)<1e-15:continue
  for position,index in enumerate(key):
   mode,channel=divmod(index,6)
   for j in range(6):
    value=-generator[channel,j] # conjugate-species covector convention
    if abs(value)<1e-15:continue
    word=list(key);word[position]=mode*6+j
    if len(set(word))<6:continue
    new=tuple(sorted(word));sign=F.permutation_sign(word)
    output[new]=output.get(new,0)+coefficient*value*sign
 return max([abs(x) for x in output.values()]+[0.])

keys,poly=F.polynomial_coefficients()
invariance=max(lie_action(row,keys,g) for row in poly for g in
 [np.kron(a,np.eye(3)) for a in generators(2)]+[np.kron(np.eye(2),a) for a in generators(3)])
assert invariance<1e-12
assert np.linalg.matrix_rank(poly)==2

zs=np.array([complex(*a) for a in spec['external_z']]);fixtures=[];rows=[]
for L in spec['widths']:
 for seed in spec['new_pool_seeds_per_width']:
  pool=F.sample_frequencies(L,seed)
  M=F.response_matrix(pool,zs);sing=np.linalg.svd(M,compute_uv=False)
  local=F.response_matrix(pool,zs,y1=F.FROZEN_Y0)
  local_relation=float(np.max(abs(local[0]*6-local[1]*9)))
  assert local_relation<1e-9*max(1.,np.max(abs(local)))
  if seed==spec['new_pool_seeds_per_width'][0]:
   full=F.selected_response(pool,zs,F.FROZEN_EXTERNAL_INDICES)
   assert abs(full-M).max()<1e-10*max(1.,abs(M).max())
   fz=F.feature_vector(F.FROZEN_Y0,pool).reshape(-1,2);fw=F.feature_vector(zs[0],pool).reshape(-1,2)
   direct=np.sum(fz[:,0]*fw[:,1]-fz[:,1]*fw[:,0])
   empirical=F.conditional_kernel(F.FROZEN_Y0,zs[0],pool)
   assert abs(direct-empirical)<1e-12
   fixtures.append(dict(L=L,full_tensor_vs_sparse_max=float(abs(full-M).max()),feature_pairing_vs_kernel_max=float(abs(direct-empirical))))
  rows.append(dict(L=L,seed=seed,singular_values=sing.tolist(),ratio=float(sing[-1]/sing[0]),
                   condition=float(sing[0]/sing[-1]),local_relation_residual=local_relation,
                   matrix_real=M.real.tolist(),matrix_imag=M.imag.tolist()))

# Independent 12-field Pfaffian sign/charge fixture.
rng=np.random.default_rng(77801);mixed=rng.normal(size=(6,6));skew=np.block([[np.zeros((6,6)),mixed],[-mixed.T,np.zeros((6,6))]])
pf=F.pfaffian(skew);det=(-1)**15*np.linalg.det(mixed);pf_error=float(abs(pf-det));assert pf_error<1e-10

ensembles=[]
for L in spec['ensemble_widths']:
 values=[]
 for rep in range(spec['ensemble_pools_per_width']):
  pool=F.sample_frequencies(L,981000+10000*L+rep);values.append(F.response_matrix(pool,zs))
 values=np.array(values);mean=values.mean(0);s=np.linalg.svd(mean,compute_uv=False)
 # Mean-of-conditional-contractions is the defined finite neural expectation.
 # EstimateMCuncertainty in every entry; no claim thatdet(meanK)=mean(detK).
 se=np.sqrt(np.mean(abs(values-mean)**2,axis=0)/len(values))
 ensembles.append(dict(L=L,n_pools=len(values),mean_real=mean.real.tolist(),mean_imag=mean.imag.tolist(),
                       singular_values=s.tolist(),singular_ratio=float(s[-1]/s[0]),
                       entry_MC_standard_errors=se.tolist(),mean_frobenius=float(np.linalg.norm(mean)),
                       MC_Frobenius_standard_error=float(np.linalg.norm(se))))

result=dict(status='COMPLETED actual finite-neural construction; no WZW block identification or learning claim',
            mathematical_checks={'charge_balance':[-6,1,1,2,2],'two_mode_probe_polynomial_rank':int(np.linalg.matrix_rank(poly)),
                                 'physical_subgroup_invariance_max':float(invariance),'mixed_det_pfaffian_sign_error':pf_error,
                                 'local_limit_relation':'6Bplus=9Bminus; localrank1',
                                 'projector_ranks':[9,6]},
            fixtures=fixtures,all_pool_rows=rows,ensemble_rows=ensembles,
            minimum_fresh_pool_singular_ratio=min(x['ratio'] for x in rows),
            maximum_fresh_pool_condition=max(x['condition'] for x in rows),
            protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest())
(ROOT/'CONSTRUCTION_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['all_pool_rows']},indent=2))
