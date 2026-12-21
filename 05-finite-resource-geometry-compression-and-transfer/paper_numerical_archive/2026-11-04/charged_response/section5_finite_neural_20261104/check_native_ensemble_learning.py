"""Post-confirmation exact-ensemble check; no training or mean-kernel Wick shortcut."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
means=json.loads((ROOT/'construction/NATIVE_EXACT_ENSEMBLE_MATRICES.json').read_text())
confirmation=json.loads((ROOT/'learning/CONFIRMATION.json').read_text())
rows=[]
for family in confirmation['results']:
    z=np.load(ROOT/'learning/confirmation'/f"family{family['family']}"/'source_data_and_state.npz')
    s=z['s_test'];w=np.array([.7,1.4,2.1])
    features=np.column_stack([np.ones(len(s)),np.sin(s[:,None]*w),np.cos(s[:,None]*w)])
    truth_beta=features@z['hidden_preparation_coefficients']
    pred_beta=z['source_beta_prediction'];least_beta=features@z['source_LS_coefficients']
    for r in means['rows']:
        # Rows of archived exact mean are probe coefficients, columns readouts.
        m=(np.array(r['mean_real'])+1j*np.array(r['mean_imag'])).T
        truth=truth_beta@m.T;pred=pred_beta@m.T;least=least_beta@m.T
        per=np.linalg.norm(pred-truth,axis=1)/np.maximum(np.linalg.norm(truth,axis=1),1e-30)
        rows.append({'family':family['family'],'L':r['L'],
                     'full_two_stage_target_RRMS':float(np.linalg.norm(pred-truth)/np.linalg.norm(truth)),
                     'source_LS_target_RRMS':float(np.linalg.norm(least-truth)/np.linalg.norm(truth)),
                     'max_per_preparation_relative_error':float(per.max()),
                     'preparations_above_10_percent':int(np.count_nonzero(per>.1)),
                     'quadrature48vs80_max':r['radial48vs80_max']})
report={'status':'SUPPLEMENTARY POST-CONFIRMATION; no refitting and no amended primary gate',
        'target':'Full Grassmann-plus-frequency expectation of actual finite-L charged polynomial',
        'evaluation_geometry':'z=[0,.37,1,1.6+.2i], y0=-.43+.27i,y1=.31+.46i',
        'frequency_average':'all203setpartitions ofsixempiricalkernel factors; analyticintegration overfrequencyangle andradialquadrature',
        'target_mapping':'Exact independently verified row-column polynomial identity commutes with frequency averaging; no KZ values',
        'rows':rows,
        'mean_RRMS_by_width':{str(L):float(np.mean([r['full_two_stage_target_RRMS'] for r in rows if r['L']==L])) for L in [4,16,64,256]}}
(ROOT/'learning/SUPPLEMENTARY_ENSEMBLE_CHECK.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report['mean_RRMS_by_width'],indent=2))
