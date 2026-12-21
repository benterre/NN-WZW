"""Trusted calibration oracle and policies; no test truth is sent to a learner.
Public metadata has already identified one candidate. Information gain is zero;
lex/random ties are fixed, and purchased responses cannot change that alignment.
"""
from paths import *
import numpy as np,itertools,time,subprocess
from public_alignment import multiset

def run():
 assert (ROOT/'confirmatory/TRANSFER_SEALED.json').exists();proto=json.loads((ROOT/'protocols/S5-T2.json').read_text());transcripts=[];totals=[]
 for q in [3,5]:
  data=json.loads((ROOT/f'stage_a/partition_records/q{q}.json').read_text());lookup=json.loads((ROOT/f'stage_a/oracle_calibration/q{q}.json').read_text())['allowed_answers'];pool=[tuple(t) for t in data['partitions'][0]['calibration_pool']];budgets=proto['query_budgets'][str(q)];calls=[];unique=set();groups=set()
  out=ROOT/f'confirmatory/query_policy_q{q}';out.mkdir(exist_ok=True)
  proc=subprocess.run([sys.executable,str(ROOT/'src/query_policy.py'),str(ROOT/f'stage_a/query_capabilities/q{q}'),str(out)],capture_output=True,text=True)
  if proc.returncode:raise RuntimeError(proc.stderr)
  request_hash=sha(out/'requests.json');requests=json.loads((out/'requests.json').read_text())
  # All requests are frozen by an unprivileged separate process before oracle reads.
  for request in requests:
   partition=request['partition_seed'];gi=request['gauge'];policy=request['policy'];p=next(p for p in data['partitions'] if p['seed']==partition);testgroups={multiset(t) for t in p['target_test']};assert not testgroups&{multiset(t) for t in pool}
   ordered=request['requests']
   reads=[]
   for req in ordered[:max(budgets)]:
    tg=req['query_gauged'];t=tuple(req['coefficient_unit_original']);answer=int(lookup[','.join(map(str,t))]);unit=tuple(t);assert unit not in {tuple(r['coefficient_unit_original']) for r in reads};closure=[t] if t[0]==t[1] else [t,(t[1],t[0],t[2])];reads.append({'call':len(reads)+1,'query_gauged':tg,'coefficient_unit_original':t,'answer':answer,'input_pair_equivalence_closure':closure,'full_group_excluded_from_test':multiset(t),'candidate_classes_before':1,'candidate_classes_after':1,'information_gain':0.});calls.append(unit);unique.add(unit);groups.add(multiset(t))
   transcripts.append({'Q':q,'partition_seed':partition,'gauge':gi,'policy':policy,'reuse_over_initializations':list(range(5)),'budgets':budgets,'prefixes':[{'m':m,'reads':reads[:m],'unique_coefficient_units':m,'duplicate_calls':0,'selected_prediction':'same source-inferred selected model; metadata unique alignment'} for m in budgets],'request_sha256_before_oracle':request_hash,'initial_metadata_candidate_classes':1,'test_mask_sha256':hashlib.sha256(json.dumps(p['target_test']).encode()).hexdigest()})
  totals.append({'Q':q,'transcript_trials':sum(r['Q']==q for r in transcripts),'actual_oracle_calls_executed':len(calls),'distinct_coefficients_across_all_trials':len(unique),'duplicates_across_trials':len(calls)-len(unique),'distinct_calibration_multiset_groups':len(groups),'target_labelled_development_calls':0,'observed_coefficients_used_in_student_training':0,'policy_development_target_calls':0,'deployment_counts':'m per policy prefix; never multiplied by reused model initialization count','investigator_evaluator_only_access':'full known tensor for algebraic checks/scoring; not learner access or a novel information-theoretic unknown tensor'})
 dump(ROOT/'confirmatory/query_transcripts.json',transcripts);dump(ROOT/'confirmatory/query_accounting.json',totals);print(json.dumps(totals,indent=2))
if __name__=='__main__':run()
