"""Supplementary exactensemble evaluation for already frozen native geometry.
No probe/training modification and no new fitting.
"""
from pathlib import Path
import json,hashlib
import numpy as np
from ensemble_exact import ExactMoments
import finite_probe as F

ROOT=Path(__file__).resolve().parent
zs=np.array([0.,.37,1.,1.6+.2j])
low=ExactMoments(zs,n_radial=48);high=ExactMoments(zs,n_radial=80)
rows=[]
for L in [4,16,64,256]:
 a,b=low.response(L),high.response(L);s=np.linalg.svd(b,compute_uv=False)
 e=float(abs(a-b).max());assert e<1e-10*max(1.,abs(b).max())
 rows.append(dict(L=L,mean_real=b.real.tolist(),mean_imag=b.imag.tolist(),
                  singular_values=s.tolist(),condition=float(s[0]/s[-1]),radial48vs80_max=e))
result={'status':'Supplementary postconfirmation exactfrequencyaverage; no retraining or amendedprimarygate',
        'external_z':[[float(z.real),float(z.imag)] for z in zs],
        'source_sha256':hashlib.sha256((ROOT/'finite_probe.py').read_bytes()).hexdigest(),
        'scope':'actualfinite-neuralmean6kernelproduct from203setpartitions; notWick(meanK)',
        'rows':rows}
(ROOT/'NATIVE_EXACT_ENSEMBLE_MATRICES.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
