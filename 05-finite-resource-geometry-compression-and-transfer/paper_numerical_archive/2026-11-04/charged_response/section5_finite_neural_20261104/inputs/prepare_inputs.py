"""One-time provenance-preserving extraction of public physical polynomial inputs.

This preparation command needs the identified earlier releases. Portable replay
uses verify_inputs.py and the included arrays/backend instead.
"""
from pathlib import Path
import hashlib,json,shutil,numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIOR=ROOT.parent/'section5_capstone_20261104'
UPGRADE=(Path(__file__).resolve().parent / '../../../section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104')
BACKEND=UPGRADE/'inputs/NNWZW_Section5_Remediation_20261104/original/cbf98f4/nnwzw'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run():
    arrays=[]
    for side in ['su2_3','su3_2']:
        source=PRIOR/'physical_probe'/f'{side}_physical_capability.npz'
        target=HERE/source.name
        with np.load(source,allow_pickle=False) as z:
            keys=[k for k in z.files if k in ['depth','width','sectors_json','labels_json'] or (k.startswith('c') and k[1:2].isdigit())]
            selected={key:z[key].copy() for key in keys}
            omitted=sorted(set(z.files)-set(keys))
        np.savez(target,**selected)
        records=[]
        for key,a in selected.items():
            records.append({'key':key,'shape':list(a.shape),'dtype':a.dtype.str,
                            'sha256_C_order_array_bytes':hashlib.sha256(a.tobytes(order='C')).hexdigest()})
        arrays.append({'path':target.relative_to(HERE).as_posix(),'sha256':sha(target),
                       'source_path':str(source),'source_sha256':sha(source),
                       'selected_arrays':records,'omitted_keys':omitted,
                       'purpose':'fixed charged Riesz polynomial coefficients and sector/representation metadata; no training/evaluation response labels'})
    vendor=HERE/'vendor/nnwzw'
    if vendor.exists():raise RuntimeError('Preserve existing vendor copy; do not overwrite.')
    shutil.copytree(BACKEND,vendor,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.DS_Store'))
    vendor_records=[]
    for target in sorted(p for p in vendor.rglob('*') if p.is_file()):
        original=BACKEND/target.relative_to(vendor)
        assert sha(target)==sha(original)
        vendor_records.append({'path':target.relative_to(HERE).as_posix(),'sha256':sha(target),
                               'source_path':str(original)})
    bases=HERE/'manuscript_baselines';bases.mkdir(exist_ok=True)
    baselines=[]
    for source in [PRIOR/'manuscript/CANONICAL_CAPSTONE_CANDIDATE.tex',UPGRADE/'manuscript/CANONICAL_UPGRADED.tex']:
        target=bases/source.name;shutil.copyfile(source,target);assert sha(source)==sha(target)
        baselines.append({'path':target.relative_to(HERE).as_posix(),'sha256':sha(target),'source_path':str(source),'source_sha256':sha(source)})
    result={'scope':'read-only original input extraction; no frozen scientific code modified',
            'polynomial_input_arrays':arrays,'vendor_backend_source':str(BACKEND),
            'vendor_files':vendor_records,'manuscript_baselines':baselines}
    (HERE/'INPUT_PROVENANCE.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'polynomial_files':len(arrays),'vendor_files':len(vendor_records),'manuscript_baselines':baselines},indent=2))

if __name__=='__main__':run()
