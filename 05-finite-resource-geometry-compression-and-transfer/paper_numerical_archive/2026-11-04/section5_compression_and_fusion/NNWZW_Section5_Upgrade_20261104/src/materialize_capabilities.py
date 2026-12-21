"""Trusted deterministic materialization, reconstructed from the pre-freeze commands.
Default verifies byte identities without writing. --write is for a NEW workspace.
"""
from paths import *
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--write',action='store_true');args=parser.parse_args();checks=[]
for q in [3,5]:
 r=json.loads((ROOT/f'stage_a/trusted/q{q}.json').read_text());pool=r['partitions'][0]['calibration_pool']
 files={f'stage_a/partition_records/q{q}.json':{k:r[k] for k in ['Q','metadata','partitions','gauges']},f'stage_a/oracle_calibration/q{q}.json':{'allowed_answers':{','.join(map(str,t)):r['target_tensor'][t[0]][t[1]][t[2]] for t in pool}},f'stage_a/query_capabilities/q{q}/job.json':{'metadata':r['metadata'],'gauges':r['gauges'],'pool':pool,'Q':q}}
 for rel,obj in files.items():
  data=(json.dumps(obj,indent=2)+'\n').encode();h=hashlib.sha256(data).hexdigest();p=ROOT/rel
  if args.write:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
  assert sha(p)==h,rel;checks.append({'path':rel,'derived_bytes_sha256':h,'matches_frozen_file':True})
dump(ROOT/'replay/capability_materialization.json',checks)
