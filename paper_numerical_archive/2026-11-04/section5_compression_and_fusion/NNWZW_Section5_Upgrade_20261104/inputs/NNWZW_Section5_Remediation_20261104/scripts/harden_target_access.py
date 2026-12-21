from common import *
from types import SimpleNamespace
# Executed after the initial run; only extract metadata, no protocol choices.
for label,L,R,q,_ in PAIRS:
 rec=json.loads((BASE/f'corrected/fusion_arrays_{L[0]}_{L[1]}.json').read_text())
 d=rec['sides']['target']
 write(BASE/f'new_grouped/public_metadata_q{q}.json',{'label':label,'L':L,'R':R,'Q':q,'theta':rec['theta_target_to_source'],'target_parts':d['partitions_in_backend_order'],'target_orbits':d['orbits'],'allowed_information':'integrable weights, simple-current orbits and exact correspondence; contains NO target fusion tensor or coefficients'})
