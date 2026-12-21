from compression_v2 import *
import inspect,resource
start=time.perf_counter();rows=[];fixtures={};rng=np.random.default_rng(120041)
# Independent complex-bilinear sewing fixture: transpose, not conjugate transpose.
Z=rng.normal(size=(5,3))+1j*rng.normal(size=(5,3));g=Z.T@Z;c=rng.normal(size=(3,2))+1j*rng.normal(size=(3,2));d=rng.normal(size=(3,2))+1j*rng.normal(size=(3,2));R=np.eye(3)+.1*(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))
a=d.T@np.linalg.solve(g,c);b=(R.T@d).T@np.linalg.solve(R.T@g@R,R.T@c);fixtures['complex_bilinear_covariance_max']=float(abs(a-b).max());assert abs(a-b).max()<1e-10
fixtures['wrong_hermitian_fixture_difference']=float(np.linalg.norm(a-d.conj().T@np.linalg.solve(Z.conj().T@Z,c)));assert fixtures['wrong_hermitian_fixture_difference']>1e-3
# Independently calculable physical plus null direction.
G=np.diag([2.,3.,0.]);L=np.diag([1/np.sqrt(2),1/np.sqrt(3),0.])[:,:2];C=np.array([[1.],[2.],[0.]]);D=np.array([[3.],[4.],[0.]])
fixtures['small_reduced_sewing']=((L.T@D).T@np.linalg.solve(L.T@G@L,L.T@C)).item();assert abs(fixtures['small_reduced_sewing']-(1.5+8/3))<1e-12
for name,mm,mp in CONFIGS:
 t0=time.perf_counter();r=ReducedTask(name,mm,mp);q0,pairs=flag_chart(r.task);dimen=len(pairs);assert dimen==mm*mp+r.m*(48-r.m);z=rng.normal(size=dimen);z*=.2/np.linalg.norm(z)/np.sqrt(2);zt=torch.tensor(z,dtype=DT,requires_grad=True);q=frame(zt,q0,pairs,r.m)
 x=np.linspace(.1,.9,17);ref={l:torch.tensor(v,dtype=DT) for l,v in r.reference_curves(x).items()}
 t1=time.perf_counter();coef,diag=r.coefficients(q,return_diagnostics=True);pred=r.curves(coef,x);loss=squared_error(pred,ref);loss.backward();one_gradient=time.perf_counter()-t1
 direction=rng.normal(size=dimen);direction/=np.linalg.norm(direction);der=float(zt.grad.numpy()@direction);eps=1e-5
 def val(v):
  with torch.no_grad():return float(squared_error(r.curves(r.coefficients(frame(torch.tensor(v,dtype=DT),q0,pairs,r.m)),x),ref))
 fd=(val(z+eps*direction)-val(z-eps*direction))/(2*eps);assert abs(fd-der)<2e-4*max(1.,abs(fd),abs(der)),(name,fd,der)
 # Reference metric-covariant reduced soft inverse, general nonorthogonal basis.
 transformed={l:[] for l in r.lifts}
 for l,lifts in r.lifts.items():
  for li in lifts:
   T=np.eye(li.shape[1])+.05*rng.normal(size=(li.shape[1],li.shape[1]));transformed[l].append(li@T)
 with torch.no_grad():
  base=r.coefficients(q.detach());changed=r.coefficients(q.detach(),transformed)
  basis=max(float(abs(base[l]-changed[l]).max()) for l in base)
  assert basis<1e-6,(name,basis)
  # Independently calculate reduced contraction with NumPy.
  grams,norms=r.grams(q.detach());ind=[]
  for l in base:
   out=[]
   for n,gq in enumerate(grams[l]):
    li=r.lifts[l][n];gr=li.T@gq.numpy()@li;cc=li.T@r.c[l][n];dd=li.T@r.d[l][n]
    out.append(r.task.phi[l].numpy()@(dd.T@gr@np.linalg.solve(gr@gr+r.tau*r.tau*np.eye(len(gr)),cc)).reshape(-1))
   ind.append(float(np.max(abs(np.array(out)-base[l].numpy()))))
  assert max(ind)<1e-6,(name,ind)
  lifted={l:[li.copy() for li in ls] for l,ls in r.lifts.items()};hasnull=False
  for l in lifted:
   for n,li in enumerate(lifted[l]):
    null=r.nulls[l][n]
    if null.size:lifted[l][n]=li+null@(.03*rng.normal(size=(null.shape[1],li.shape[1])));hasnull=True
  liftchanged=r.coefficients(q.detach(),lifted);liftdef=max(float(abs(base[l]-liftchanged[l]).max()) for l in base)
  # Corrupt physical subspace by removing a coupled reduced direction.
  corrupt={l:[li.copy() for li in ls] for l,ls in r.lifts.items()};label=next(iter(corrupt));grade=next(n for n,li in enumerate(corrupt[label]) if li.shape[1]>1);li=corrupt[label][grade];cn=li.T@r.c[label][grade];j=int(np.argmax(np.linalg.norm(cn,axis=1)));corrupt[label][grade]=np.delete(li,j,axis=1);corcoef=r.coefficients(q.detach(),corrupt);corruption=max(float(abs(base[l]-corcoef[l]).max()) for l in base);assert corruption>1e-8
  # Old bug fixture: stored quotient can be destroyed without changing old output.
  olda=r.task.coefficients(q.detach());saved=r.task.quotient;r.task.quotient={l:[torch.zeros_like(u) for u in us] for l,us in saved.items()};oldb=r.task.coefficients(q.detach());r.task.quotient=saved;olddep=max(float(abs(olda[l]-oldb[l]).max()) for l in olda);assert olddep==0
  # Block-gauge and sea/particle mixing fixtures.
  U=torch.eye(r.m,dtype=DT)
  for lo,hi in [(0,mm),(mm,r.m)]:
   rr=torch.tensor(rng.normal(size=(hi-lo,hi-lo)),dtype=DT);U[lo:hi,lo:hi]=torch.matrix_exp(.1*(rr-rr.T))
  gauged=r.coefficients(q.detach()@U);gauge=max(float(abs(base[l]-gauged[l]).max()) for l in base);assert gauge<1e-6,(name,gauge)
  U=torch.eye(r.m,dtype=DT);ang=.2;U[0,0]=U[mm,mm]=np.cos(ang);U[0,mm]=-np.sin(ang);U[mm,0]=np.sin(ang);qm=q.detach()@U;mix=r.coefficients(qm);mixdiff=max(float(abs(base[l]-mix[l]).max()) for l in base)
  assert mixdiff>1e-8
  totalP=float(abs(q.detach()@q.detach().T-qm@qm.T).max());assert totalP<1e-12
  nm=FlagModel('N',z,51);dm=FlagModel('D',z,51);initialframe=float(abs(frame(nm(),q0,pairs,r.m)-frame(dm(),q0,pairs,r.m)).max());assert initialframe<1e-12
  # Endpoint/grade reference convergence with independent KZ recursion.
  xx=np.array([.1,.2,.5,.8,.85,.9]);cert=r.certified_curves(xx,terms=150);c60=r.certified_curves(xx,terms=80);reference=r.reference_curves(xx);referr={l:(np.linalg.norm(reference[l]-cert[l],axis=1)/np.maximum(np.linalg.norm(cert[l],axis=1),1e-14)).tolist() for l in cert};serieserr=max(float(np.max(abs(cert[l]-c60[l]))) for l in cert)
 row={'configuration':f'{name}_m{mm}+{mp}','setup_seconds':r.setup_seconds,'full_stage_fixture_seconds':time.perf_counter()-t0,'single_gradient_seconds':one_gradient,'flag_dimension':dimen,'expected_dimension':mm*mp+r.m*(48-r.m),'D_N_initial_frame_max':initialframe,'FD_directional':fd,'autograd_directional':der,'basis_covariance_max':basis,'independent_contraction_max':max(ind),'old_stored_quotient_corruption_difference':olddep,'new_physical_subspace_corruption_difference':corruption,'null_lift_difference':liftdef,'has_reference_null':hasnull,'block_gauge_max':gauge,'sea_particle_mixing_coefficient_difference':mixdiff,'total_projector_mixing_change':totalP,'spectra':r.spectra,'compressed_diagnostics':diag,'reference_vs_certified_by_node':referr,'reference_convergence_nodes':xx,'KZ_80_vs_150_max':serieserr,'scope':'fixed-lift reference-reduced Galerkin; null descent not assumed'}
 rows.append(row);print(row['configuration'],'gradient_s',round(one_gradient,4),'liftdef',liftdef,'basis',basis,flush=True)
dump(ROOT/'stage_a/compression_checks.json',{'utc':utc(),'fixtures':fixtures,'conditions':rows,'wall_seconds':time.perf_counter()-start,'max_rss':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
