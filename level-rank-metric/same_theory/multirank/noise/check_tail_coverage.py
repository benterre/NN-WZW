"""Exact rare-band probabilities for the actually executed alpha-two raw cells."""
import json
from pathlib import Path
import numpy as np
from hermitian import Law


def main():
    law=Law();pi=Law(law.ir,.045,law.eps).L(2.)/law.L(2.);rows=[]
    for name,q in [('A',2),('B',12)]:
        n=q*32*4096
        rows.append({'model':name,'width':32,'networks':4096,'active_independent_Cartan_pools':q,
                     'band':[.03,.045],'one_feature_probability':pi,'expected_band_features':n*pi,
                     'miss_probability':float(np.exp(n*np.log1p(-pi))),
                     'at_least_one_network_band_probability':float(-np.expm1(q*32*np.log1p(-pi)))})
    out=Path(__file__).resolve().parent/'results/raw_matrices_v1/rare_band_coverage.json'
    out.write_text(json.dumps({'status':'probabilities for the actual executed alpha-two raw cells; not illustrative width8192',
                               'records':rows},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
