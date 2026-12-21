"""Supplementary no-refit D4 extension; D3 remains the frozen primary."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'learning'
def rrms(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))

def main():
    source=ROOT/'continuum/GRADE4_RESPONSES.npz';z=np.load(source)
    protocol={'utc':datetime.now(timezone.utc).isoformat(),'status':'Supplementary new D4 prepared-target check; previous D3 learning and public D4 basis outcomes known',
              'new_fits':0,'all_families':'same ten source-selected learners; all Cartesian test pairs retained',
              'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
              'scope':'D3 remains frozen primary; no model or source selection changes'}
    path=OUT/'GRADE4_NO_REFIT_PROTOCOL.json';assert not path.exists();path.write_text(json.dumps(protocol,indent=2)+'\n')
    previous=ROOT.parent/'section5_finite_neural_20261104/ensemble_learning'
    rows=[]
    for file in sorted(OUT.glob('PRIMARY_*.npz')):
        direction='B_to_A' if 'B_to_A' in file.name else 'A_to_B'
        family=int(file.stem.split('family')[1]);d=np.load(file)
        pair=np.load(previous/direction/f'family{family}'/'source_data.npz')['P0']
        indices=[int(np.flatnonzero(np.isclose(z['x'],x))[0]) for x in d['x']]
        side='su2_3' if direction=='B_to_A' else 'su3_2'
        h=z[f'{side}_D4_response'][indices]@np.linalg.inv(pair)
        truth=np.einsum('xij,sj->sxi',h,d['true_preparation'])
        pred=np.einsum('xij,sj->sxi',h,d['source_preparation_estimate'])
        rows.append({'direction':direction,'family':family,'native_RRMS':rrms(pred,truth),
                     'prediction_KZ_RRMS':rrms(pred,d['KZ_target']),'physical_native_KZ_RRMS':rrms(truth,d['KZ_target'])})
    summaries=[]
    for direction in ['A_to_B','B_to_A']:
        selected=[r for r in rows if r['direction']==direction]
        summaries.append({'direction':direction,**{k:float(np.mean([r[k] for r in selected])) for k in ['native_RRMS','prediction_KZ_RRMS','physical_native_KZ_RRMS']},
                          'max_family_prediction_KZ_RRMS':max(r['prediction_KZ_RRMS'] for r in selected)})
    report={'status':'COMPLETED supplementary D4 allten no-refit preparedtargets','protocol':protocol,'rows':rows,'summaries':summaries}
    (OUT/'GRADE4_NO_REFIT_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(summaries,indent=2))

if __name__=='__main__':main()
