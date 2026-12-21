from compression_v2 import *
rows=[];xx=np.array([.1,.2,.5,.8,.85,.9])
for name,mm,mp in CONFIGS:
 base=None;window=[]
 for width in [3,4,5]:
  r=ReducedTask(name,mm,mp,width=width);q=torch.tensor(r.task.ref.hardy_isometry(mm,mp),dtype=DT)
  with torch.no_grad():co=r.coefficients(q)
  if width==3:base={l:v.numpy() for l,v in co.items()}
  diff=max(float(abs(co[l].numpy()-base[l]).max()) for l in co);window.append({'M':width,'coefficient_difference_from_M3':diff,'one_particle_dimension':r.task.ref.dim})
 # Reference grade series calculated independently from KZ residues, not from compressed code.
 r=ReducedTask(name,mm,mp);r0,r1=r.kz['residue_0'],r.kz['residue_1'];curves={};series={}
 for label,_ in r.task.channels:
  v0=(r.task.phi[label].numpy()@r.blocks[label].tensors[0].reshape(-1).real).astype(complex);a=float(r.task.alphas[label]);coeff=[v0];run=v0.copy()
  for n in range(1,180):v=np.linalg.solve(r0-(a+n)*np.eye(len(r0)),r1@run);coeff.append(v);run+=v
  exact=np.array([[x**(a+n) for n in range(180)] for x in xx])@np.array(coeff);order=[]
  for D in [1,2,3,4,5,8,12,24]:
   approx=np.array([[x**(a+n) for n in range(D+1)] for x in xx])@np.array(coeff[:D+1]);order.append({'D':D,'relative_error_by_node':(np.linalg.norm(approx-exact,axis=1)/np.linalg.norm(exact,axis=1)).tolist()})
  series[label]=order
 rows.append({'configuration':f'{name}_m{mm}+{mp}','nodes':xx,'Hardy_window_stability':window,'reference_grade_convergence_independent_KZ':series,'interpretation':'window stability is for Hardy fixture only; reference affine target independent of M; grade convergence is independent KZ truncation, no all-grade compressed theorem'})
 print(name,mm,mp,'window fixture complete',flush=True)
dump(ROOT/'stage_a/reference_convergence.json',rows)
