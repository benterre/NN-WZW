from common import *
import csv
fchecks=[]
p=G.load_pair('x',(3,4),(4,3))
for side,nk,d in [('left',(3,4),p['left']),('right',(4,3),p['right'])]:
 saved=np.load(ORIGINAL/f'campaigns/level_rank_learning_interface_v1/{side}_features.npz');generated=A.side_features(*nk,d);delta=float(np.max(abs(saved['full_local']-generated)));assert delta==0
 fchecks.append({'side':side,'theory':nk,'saved_input':f'campaigns/level_rank_learning_interface_v1/{side}_features.npz','max_abs_difference':delta,'normalization':'raw full_local; no learned statistics'})
from nnwzw.interface.level_rank_features import quadratic_casimir,dynkin_index,conformal_weight
assert quadratic_casimir((1,),2)==1.5 and dynkin_index((1,),2)==1
write(BASE/'corrected/saved_feature_checks.json',{'comparison':fchecks,'SU2_fundamental_C2':str(quadratic_casimir((1,),2)),'SU2_fundamental_index':str(dynkin_index((1,),2)),'SU2_level5_fundamental_h':str(conformal_weight((1,),2,5)),'other_pair_saved_feature_arrays':'not separately persisted; raw feature generation recovered; no rescaling performed'})
rows=list(csv.DictReader((ORIGINAL/'campaigns/level_rank_gauge_transfer_confirmation_v1/mlp_results.csv').open()));mapping=[]
for r in rows:
 q=3 if 'SU(5)' in r['pair'] else 5;ss=int(r['split_seed']);ini=int(r['init_seed']);k=tuple(json.loads(r['class_original']));mapping.append({'pair':r['pair'],'gauge':int(r['gauge']),'method':r['method'],'split_seed':ss,'init_seed':ini,'concrete_map_original':k,'teacher_id':f'original_q{q}_split{ss}_init{ini}_teacher','student_id':f'original_q{q}_split{ss}_init{ini}_map'+''.join(map(str,k)),'student_selected_epoch':int(r['student_selected_epoch']),'checkpoint_file':'NOT_PERSISTED','target_mae':float(r['target_mae'])})
write(BASE/'corrected/original_model_reuse.json',mapping)
write(BASE/'corrected/original_fit_accounting.json',{'score_rows':len(rows),'teachers':len(set(r['teacher_id'] for r in mapping)),'student_training_problems':len(set(r['student_id'] for r in mapping)),'explicit_relabelling_check_additional_fits_from_code':12,'saved_optimized_models':'none recovered; counts derived from recovered driver/cache keys, not checkpoint counts'})
