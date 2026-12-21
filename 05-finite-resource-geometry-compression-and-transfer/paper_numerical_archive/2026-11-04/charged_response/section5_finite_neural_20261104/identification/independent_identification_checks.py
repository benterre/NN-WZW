"""Read-only numerical invariants against certified KZ and saved native banks."""
from pathlib import Path
import sys,json,numpy as np
ROOT=Path(__file__).resolve().parent
from check_block_identification import R0A,R1A,R0B,R1B
sys.path.insert(0,str(ROOT.parents[1]/'section5_capstone_20261104/design_probe'))
from paired_covector import load_systems

def invariants(s):
    a,b=s['residue_0'],s['residue_1']
    return np.array([np.trace(a),np.trace(b),np.linalg.det(a),np.linalg.det(b),np.trace(a@b)])

def main():
    sa,sb,p=load_systems();errs=[]
    for s,a,b in [(sa,R0A,R1A),(sb,R0B,R1B)]:
        err=float(abs(invariants(s)-invariants({'residue_0':a,'residue_1':b})).max())
        assert err<1e-12;errs.append(err)
    checks=[]
    for f in sorted((ROOT/'highwidth_frozen').glob('L*.npz')):
        z=np.load(f);idx=np.where(z['x']==.2)[0][0]
        for key in ['source_native','target_native']:
            s=float(np.linalg.svd(z[key][idx],compute_uv=False).min());assert s>.9
            checks.append(dict(file=f.name,side=key,basepoint_min_singular_value=s,
                               basepoint_isometry_not_imposed=float(abs(z[key][idx]-np.eye(2)).max())))
    result=dict(canonical_KZ_residue_invariants_vs_certified_code_max_errors=errs,
                highwidth_preparation_map_rankchecks=checks,
                minimum_basepoint_singular_value=min(x['basepoint_min_singular_value'] for x in checks))
    (ROOT/'IDENTIFICATION_INDEPENDENT_CHECKS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':'PASS','KZ_invariant_max':max(errs),'native_preparation_min_singular_value':result['minimum_basepoint_singular_value']},indent=2))

if __name__=='__main__':main()
