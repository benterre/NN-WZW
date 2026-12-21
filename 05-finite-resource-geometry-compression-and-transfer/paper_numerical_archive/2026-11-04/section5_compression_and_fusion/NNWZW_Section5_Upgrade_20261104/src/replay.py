"""Clean-process self-reproduction with separate NumPy/SciPy forward/metric code."""
from paths import *
import numpy as np,math,time,itertools

def independent_mlp(arr,metadata,triples,sym):
 x=(np.asarray(metadata['features'])-arr['normalizer_mean'])/arr['normalizer_scale'];encoded=np.tanh(x.dot(arr['W1'])+arr['b1']);orbit=np.stack([encoded[ids].mean(axis=0) for ids in metadata['orbits']]);a,b,c=[orbit[np.array(triples)[:,i]] for i in range(3)]
 phi=np.column_stack([a+b,a*b,c]) if sym=='S2' else np.column_stack([a+b+c,a*b+a*c+b*c,a*b*c]);h=np.tanh(phi.dot(arr['W2'])+arr['b2']);pr=(h.dot(arr['W3'])+arr['b3']).reshape(-1);return pr,orbit

def group_mae(pred,y,triples):
 groups={}
 for t,p,v in zip(triples,pred,y):groups.setdefault(tuple(sorted(t)),[]).append(abs(float(p)-float(v)))
 return math.fsum(math.fsum(v)/len(v) for v in groups.values())/len(groups)

def transfer():
 manifest=json.loads((ROOT/'confirmatory/transfer_manifest.json').read_text());rows=[];start=time.perf_counter()
 for job in manifest:
  t0=time.perf_counter();out=ROOT/'confirmatory/transfer'/job['id'];cap=json.loads((ROOT/'confirmatory/transfer_capabilities'/job['id']/'job.json').read_text());pred=json.loads((out/'predictions.json').read_text());seal=json.loads((out/'selection_seal.json').read_text());models={r['id']:r for r in seal['models']};teacher={}
  for name in ['teacher_S2','teacher_S3']:
   arr=np.load(out/models[name]['checkpoint']);pr,orb=independent_mlp(arr,cap['metadata']['source'],cap['source_validation'],name[-2:]);error=group_mae(pr,cap['source_validation_labels'],cap['source_validation']);assert abs(error-models[name]['info']['validation_group_MAE'])<1e-10;teacher[name]=arr
  maxdifference=0.;maxselection=0.;symmax=0.;minorbit=float('inf')
  for name,values in pred['models'].items():
   arr=np.load(out/models[name]['checkpoint']);sym='S3' if name=='student_S3' else 'S2';calculated,orbit=independent_mlp(arr,cap['metadata']['target'],pred['target_test'],sym);delta=float(np.max(abs(calculated-values)));maxdifference=max(maxdifference,delta)
   swap=[(t[1],t[0],t[2]) for t in pred['target_test']];sw,_=independent_mlp(arr,cap['metadata']['target'],swap,sym);symmax=max(symmax,float(np.max(abs(sw-calculated))));minorbit=min(minorbit,min(np.linalg.norm(orbit[i]-orbit[j]) for i in range(len(orbit)) for j in range(i)))
   k=seal['inferred_map'] if name=='student_S3' else list(map(int,name.split('_')[-1]));src_t=[tuple(k[a] for a in t) for t in cap['target_validation']];pseudo,_=independent_mlp(teacher['teacher_'+sym],cap['metadata']['source'],src_t,sym);pva,_=independent_mlp(arr,cap['metadata']['target'],cap['target_validation'],sym);selected=group_mae(pva,pseudo,cap['target_validation']);maxselection=max(maxselection,abs(selected-models[name]['info']['validation_group_MAE']))
  assert maxdifference<1e-10 and maxselection<1e-10 and symmax<1e-10
  events=json.loads((out/'run_record.json').read_text())['events'];assert all(e['allowed'] for e in events)
  rows.append({'id':job['id'],'replayed_models':len(models),'prediction_max_difference':maxdifference,'selection_max_difference':maxselection,'input_pair_symmetry_max':symmax,'min_orbit_encoder_distance':float(minorbit),'all_runtime_file_events_allowed':True,'wall_seconds':time.perf_counter()-t0})
 dump(ROOT/'replay/transfer.json',{'jobs':rows,'wall_seconds':time.perf_counter()-start,'checkpoint_models_replayed':sum(r['replayed_models'] for r in rows),'independent_collaborator_reproduction':'PENDING; this is a clean-process self-reproduction'})

def independent_rrms(pred,ref,idx):
 num=den=0.
 for l in ref:
  a=np.asarray(pred[l])[idx].ravel();b=np.asarray(ref[l])[idx].ravel();num+=math.fsum(float(abs(x-y)**2) for x,y in zip(a,b));den+=math.fsum(float(abs(y)**2) for y in b)
 return math.sqrt(num/den)

def compression():
 from compression_v2 import ReducedTask,CONFIGS,DT
 import scipy.linalg,torch
 rows=[];tstart=time.perf_counter();cells=json.loads((ROOT/'scoring/compression_cells.json').read_text())
 for name,mm,mp in CONFIGS:
  r=ReducedTask(name,mm,mp);tag=f'{name}_m{mm}+{mp}';root=ROOT/'confirmatory/compression'/tag;target=np.load(ROOT/'scoring/compression'/tag/'targets.npz');ref={k[4:]:target[k] for k in target.files if k.startswith('ref_')};cert={k[5:]:target[k] for k in target.files if k.startswith('cert_')};idx=np.where(np.isin(target['block'],[2,4]))[0];saved=np.load(root/'reference_and_lifts.npz')
  for case in [x for x in cells if x['configuration']==tag]:
   t0=time.perf_counter();path=ROOT/case['frame_path'];Q=np.load(path)['Q'];statecheck=None
   if case['arm'] in ['D','N','P']:
    state=torch.load(path.parent/'optimizer_and_parameters.pt',map_location='cpu')['model_state'];params={k:v.numpy() for k,v in state.items()};arr=np.load(path);z=params['z'] if 'z' in params else np.tanh(params['x']@params['w1']+params['b1'])@params['w2']+params['b2'];A=np.zeros((48,48))
    for v,(i,j) in zip(z,arr['pairs']):A[i,j]=v;A[j,i]=-v
    independentQ=arr['q0']@scipy.linalg.expm(A)[:,:mm+mp];statecheck=float(abs(Q-independentQ).max());assert statecheck<1e-10
   p=np.load(ROOT/case['prediction_path']);pred={l:p[f'pred_{l}'] for l in ref};error=independent_rrms(pred,ref,idx);physical=independent_rrms(pred,cert,idx);assert abs(error-case['test_RRMS'])<1e-10*max(1.,error);assert abs(physical-case['total_physical_test_RRMS'])<1e-10*max(1.,physical)
   with torch.no_grad():grams,norms=r.grams(torch.tensor(Q,dtype=DT))
   delta=0.
   for label in ref:
    cf=[]
    for n,g in enumerate(grams[label]):
     L=saved[f'{label}_grade{n}_lift'];Gref=saved[f'{label}_grade{n}_Gref'];C=saved[f'{label}_grade{n}_C'];D=saved[f'{label}_grade{n}_D'];H=L.T@Gref@L;w,v=np.linalg.eigh(H);W=(v/np.sqrt(w))@v.T;gsmall=W.T@L.T@g.numpy()@L@W;c=W.T@L.T@C;d=W.T@L.T@D;sol=np.linalg.solve(gsmall@gsmall+.01**2*np.eye(len(gsmall)),c);value=r.task.phi[label].numpy()@(d.T@gsmall@sol).reshape(-1);cf.append(value)
    cf=np.array(cf);err=float(np.max(abs(cf-p[f'coeff_{label}'])));scale=max(1.,float(np.max(abs(cf))));assert err<1e-7*scale,(tag,case['arm'],err,scale);delta=max(delta,err)
   rows.append({'configuration':tag,'arm':case['arm'],'seed':case['seed'],'frame_state_max_difference':statecheck,'independent_RRMS':error,'independent_physical_RRMS':physical,'independent_reduced_contraction_max':delta,'wall_seconds':time.perf_counter()-t0})
 dump(ROOT/'replay/compression.json',{'frames':rows,'wall_seconds':time.perf_counter()-tstart,'independent_metric_and_scipy_frame_reconstruction':True,'independent_collaborator_reproduction':'PENDING'})
if __name__=='__main__':
 assert (ROOT/'confirmatory/TRANSFER_SEALED.json').exists() and (ROOT/'confirmatory/COMPRESSION_SEALED.json').exists()
 {'transfer':transfer,'compression':compression}[sys.argv[1]]()
