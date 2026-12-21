"""Unprivileged training worker: no paths.py, frozen backend or trusted import."""
import sys,json,time,itertools
from pathlib import Path
import numpy as np
from transfer_model import train,predict,kernel_fit,kernel_predict
from public_alignment import infer_map,map_triple
from capabilities import install_guard,validate_public

def js(p,obj):
 Path(p).write_text(json.dumps(obj,indent=2,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else (a.item() if isinstance(a,np.generic) else str(a)))+'\n')

def run(cap,out):
 cap=Path(cap).resolve();out=Path(out).resolve();events=install_guard(cap,out);bundle=json.loads((cap/'job.json').read_text());validate_public(bundle)
 if 'forbidden_fixture' in bundle:
  try:Path(bundle['forbidden_fixture']).read_text()
  except PermissionError:js(out/'forbidden_read_result.json',{'blocked':True});return
  raise AssertionError('forbidden read succeeded')
 start=time.perf_counter();meta=bundle['metadata'];src=meta['source'];tar=meta['target'];q=len(src['orbits']);inferred=infer_map(tar,src);featuresR=np.array(src['features']);featuresL=np.array(tar['features']);sf=bundle['source_fit'];sv=bundle['source_validation'];tr=bundle['target_fit'];va=bundle['target_validation'];te=bundle['target_test'];seed=bundle['init_seed'];split=bundle['partition_seed'];epochs=bundle['epochs'];lr=bundle['lr'];sy=np.array(bundle['source_fit_labels']);vy=np.array(bundle['source_validation_labels'])
 models=[];preds={};total_epochs=0
 def save(model,info,name):
  np.savez(out/(name+'.npz'),**model.p,normalizer_mean=info['mean'],normalizer_scale=info['scale']);models.append({'id':name,'info':info,'checkpoint':name+'.npz'})
 teacher,info=train(featuresR,src['orbits'],sf,sy,sv,vy,710000+100*split+seed,lr,epochs);save(teacher,info,'teacher_S2');total_epochs+=epochs
 # No target test or its mapped source inputs are predicted during student fit.
 source_needed=sorted(set(map(lambda t:map_triple(k,t),tr+va) for k in [])) if False else None
 mappings=[tuple(k) for k in bundle['candidate_maps']];mappings=sorted(set(mappings+[inferred]));prediction_units=sorted(set(map_triple(k,t) for k in mappings for t in tr+va));source_hat=predict(teacher,info,featuresR,src['orbits'],prediction_units);lookup=dict(zip(prediction_units,source_hat));student_ids={};devrecords=[]
 for k in mappings:
  pltr=np.array([lookup[map_triple(k,t)] for t in tr]);plva=np.array([lookup[map_triple(k,t)] for t in va]);sm,si=train(featuresL,tar['orbits'],tr,pltr,va,plva,910000+100*split+seed,lr,epochs);name='student_S2_'+''.join(map(str,k));save(sm,si,name);student_ids[k]=name;total_epochs+=epochs;devrecords.append({'map':k,'source_validation_MAE':info['validation_group_MAE'],'student_validation_pseudo_MAE':si['validation_group_MAE']})
 # Diagnostic old S3 restriction uses the same repaired input pooling/scaling.
 if bundle.get('S3_control',False):
  tm,ti=train(featuresR,src['orbits'],sf,sy,sv,vy,710000+100*split+seed,lr,epochs,sym='S3');save(tm,ti,'teacher_S3');need=sorted(set(map_triple(inferred,t) for t in tr+va));hat=dict(zip(need,predict(tm,ti,featuresR,src['orbits'],need)));sm,si=train(featuresL,tar['orbits'],tr,np.array([hat[map_triple(inferred,t)] for t in tr]),va,np.array([hat[map_triple(inferred,t)] for t in va]),910000+100*split+seed,lr,epochs,sym='S3');save(sm,si,'student_S3');total_epochs+=2*epochs
 # Persist selected state/criteria before final-test predictions are generated.
 js(out/'selection_seal.json',{'models':models,'inferred_map':inferred,'student_ids':{''.join(map(str,k)):v for k,v in student_ids.items()},'source_exact_label_units':sf+sv,'target_exact_labels_used':0,'target_test_predicted_before_selection':False})
 for rec in models:
  if rec['id'].startswith('student'):
   from transfer_model import Model
   model=Model(featuresL.shape[1],0,'S3' if rec['id']=='student_S3' else 'S2');arr=np.load(out/rec['checkpoint']);model.p={k:arr[k] for k in model.p};pr=predict(model,rec['info'],featuresL,tar['orbits'],te);preds[rec['id']]=pr.tolist()
 # Source-trained non-neural model and constant: only permitted labels.
 ks=kernel_fit(featuresR,src['orbits'],sf,sy);pr=kernel_predict(ks,[map_triple(inferred,t) for t in te]);np.savez(out/'kernel_state.npz',**ks)
 # Weighted median gives equal-source-group L1 weighting.
 from transfer_model import group_weights
 w=group_weights(sf);order=np.argsort(sy,kind='stable');median=float(sy[order[np.searchsorted(np.cumsum(w[order]),.5)]])
 js(out/'predictions.json',{'target_test':te,'models':preds,'source_kernel':pr,'source_median':median,'inferred_model':student_ids[inferred],'student_ids':{''.join(map(str,k)):v for k,v in student_ids.items()},'development_diagnostics':devrecords,'partition_seed':split,'init_seed':seed,'source_kernel_fit_units':sf})
 js(out/'run_record.json',{'wall_seconds':time.perf_counter()-start,'model_fits':len(models),'total_epochs':total_epochs,'source_label_rows_used':len(sf)+len(sv),'target_label_calls':0,'input_capability':'job.json contains public representation metadata, protected source labels, visible masks and data-independent candidate maps; no exact map or target tensor','events':events})
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
