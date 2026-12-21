"""No oracle/backend imports. Public metadata alone determines the singleton."""
import sys,json,numpy as np
from pathlib import Path
from public_alignment import infer_map
from capabilities import install_guard,validate_public
cap=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();events=install_guard(cap,out);data=json.loads((cap/'job.json').read_text());validate_public(data);q=data['Q'];pool=[tuple(t) for t in data['pool']];requests=[]
for partition in range(30):
 for gi,(sl,sr) in enumerate(data['gauges']):
  def gauged(m,s):
   r={**m};r['orbits']=[None]*q
   for a,o in enumerate(m['orbits']):r['orbits'][s[a]]=o
   return r
  derived=infer_map(gauged(data['metadata']['target'],sl),gauged(data['metadata']['source'],sr))
  options=sorted([(tuple(sorted([sl[t[0]],sl[t[1]]]))+(sl[t[2]],),t) for t in pool])
  for policy in ['source_information_gain','fixed_random']:
   order=list(range(len(options)))
   if policy=='fixed_random':order=np.random.default_rng(880000+1000*q+partition*31+gi).permutation(len(order)).tolist()
   requests.append({'partition_seed':partition,'gauge':gi,'policy':policy,'requests':[{'query_gauged':options[j][0],'coefficient_unit_original':options[j][1]} for j in order],'metadata_derived_alignment':derived,'candidate_count':1,'information_gain_before_any_answer':0.,'response_access_before_request_freeze':0})
(out/'requests.json').write_text(json.dumps(requests,indent=2)+'\n');(out/'access.json').write_text(json.dumps(events,indent=2)+'\n')
