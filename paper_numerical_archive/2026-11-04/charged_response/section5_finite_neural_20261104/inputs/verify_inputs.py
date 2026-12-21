"""Package-local verification of polynomial data, backend, and patch baselines."""
from pathlib import Path
import sys,hashlib,json,importlib,numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run():
    provenance=json.loads((HERE/'INPUT_PROVENANCE.json').read_text())
    array_count=0
    for record in provenance['polynomial_input_arrays']:
        path=HERE/record['path'];assert sha(path)==record['sha256']
        with np.load(path,allow_pickle=False) as z:
            assert sorted(z.files)==sorted(r['key'] for r in record['selected_arrays'])
            for r in record['selected_arrays']:
                a=z[r['key']]
                assert list(a.shape)==r['shape'] and a.dtype.str==r['dtype']
                assert hashlib.sha256(a.tobytes(order='C')).hexdigest()==r['sha256_C_order_array_bytes']
                array_count+=1
    for r in provenance['vendor_files']+provenance['manuscript_baselines']:
        assert sha(HERE/r['path'])==r['sha256'],r['path']
    # Import the numerical constructor normally, then override only its data-root
    # global for this new verification process. Frozen source bytes stay intact.
    sys.path.insert(0,str(ROOT/'identification'))
    modes=importlib.import_module('neural_mode_substitution')
    frozen_source_sha=sha(ROOT/'identification/neural_mode_substitution.py')
    modes.REFERENCE=HERE
    frozen=np.load(ROOT/'identification/highwidth_frozen/REFERENCE.npz',allow_pickle=False)
    coefficient_checks=[]
    for side,key in [('su2_3','source'),('su3_2','target')]:
        probe=modes.SubstitutedPhysicalProbe(side)
        cf=probe.coefficients(np.eye(probe.W))
        coefficients=np.stack([cf[row[0]] for row in probe.channels])
        expected=frozen[f'{key}_reference_coefficients']
        delta=float(abs(coefficients-expected).max());assert delta<1e-12
        coefficient_checks.append({'side':side,'local_input_to_original_frozen_CAR_coefficients_max':delta})
    assert sha(ROOT/'identification/neural_mode_substitution.py')==frozen_source_sha
    # Verify public KZ construction from the local vendored source, not a
    # historical absolute import. Refuse any preloaded nonvendor nnwzw package.
    for key in list(sys.modules):
        if key=='nnwzw' or key.startswith('nnwzw.'):del sys.modules[key]
    sys.path.insert(0,str(HERE/'vendor'))
    kz=importlib.import_module('nnwzw.blocks.kz');transport=importlib.import_module('nnwzw.blocks.transport')
    assert Path(kz.__file__).resolve().is_relative_to((HERE/'vendor').resolve())
    a=kz.kz_system([kz.su2_generators(1)]*2+[kz.su2_generators(2)]*2,[2,2,3,3],5.)
    b=kz.kz_system([kz.su3_generators(False)]*2+[kz.su3_generators(True)]*2,[3,3,3,3],5.)
    pairing=np.asarray(transport.solve_pairing(a,b)['P']).real
    pair_delta=float(abs(pairing-frozen['P']).max());assert pair_delta<1e-12
    result={'status':'PASS','package_local_inputs_verified':True,
            'array_digests_verified':array_count,'filtered_physical_files':2,
            'vendor_file_hashes_verified':len(provenance['vendor_files']),
            'manuscript_baselines_verified':provenance['manuscript_baselines'],
            'coefficient_checks':coefficient_checks,'local_vendor_pairing_max_difference':pair_delta,
            'vendor_import_relative_path':Path(kz.__file__).resolve().relative_to(HERE).as_posix(),
            'frozen_polynomial_constructor_source_unchanged':True,
            'historical_backend_or_arrays_required_for_verification':False}
    (HERE/'INPUT_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':run()
