"""Independent NumPy replay of frozen compression arrays and import manifests.

This script reads the imported releases. It never imports a production runner,
constructs physical targets, trains a model, or writes inside a release.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json,re
import numpy as np

HERE=Path(__file__).resolve().parent

def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def manifest_check(spec):
    directory,count=spec;manifest=directory/'SHA256SUMS';failures=[];verified=0;names=[];size=0
    for number,line in enumerate(manifest.read_text().splitlines(),1):
        match=re.fullmatch(r'([0-9a-fA-F]{64}) [ *](.+)',line)
        if not match:failures.append({'line':number,'reason':'invalid manifest line'});continue
        expected,name=match.groups();names.append(name);path=directory/name
        if not path.is_file():failures.append({'file':name,'reason':'missing'});continue
        actual=sha(path);size+=path.stat().st_size
        if actual==expected.lower():verified+=1
        else:failures.append({'file':name,'expected':expected,'actual':actual})
    duplicates=sorted({name for name in names if names.count(name)>1})
    return {'directory':str(directory),'manifest_sha256':sha(manifest),'expected_entries':count,
            'manifest_entries':len(names),'verified_entries':verified,'bytes_read':size,
            'failures':failures,'duplicate_paths':duplicates,
            'status':'PASS' if verified==count==len(names) and not failures and not duplicates else 'FAIL'}

def rrms(prediction,reference,indices):
    # Concatenate both channel vectors before taking a Hermitian Euclidean norm.
    # There is no per-channel ratio averaging and no mean pointwise-relative error.
    left=np.concatenate([np.asarray(a)[indices].reshape(-1) for a in prediction])
    right=np.concatenate([np.asarray(a)[indices].reshape(-1) for a in reference])
    return float(np.linalg.norm(left-right)/np.linalg.norm(right))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--archive-root',type=Path,
      default=HERE.parent);args=parser.parse_args()
    base=args.archive_root.resolve()
    upgrade=base/'section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104'
    specs=[(upgrade,8873),(base/'charged_response/section5_crown_20261104',188),
           (base/'charged_response/section5_finite_neural_20261104',536)]
    with ThreadPoolExecutor(max_workers=3) as pool:manifests=list(pool.map(manifest_check,specs))
    protocol_path=upgrade/'protocols/S5-C2.json';protocol=json.loads(protocol_path.read_text())
    tables_path=upgrade/'UNROUNDED_TABLES.json';tables=json.loads(tables_path.read_text())
    summaries={r['configuration']:r for r in tables['compression']}
    frozen={(r['configuration'],r['arm'],r['seed']):r for r in tables['compression_per_seed']}
    physical_table_path=upgrade/'manuscript/METHODS_APPENDIX.tex'
    physical_table_source=physical_table_path.read_text()
    differences=[];replays=[];conditions=[];frame_errors=[];data_paths=set()
    def compare(actual,expected):
        error=abs(float(actual)-float(expected));differences.append(error)
        if error>2e-12:raise AssertionError((actual,expected,error))
    for side,mm,mp,depth in protocol['conditions']:
        tag=f'{side}_m{mm}+{mp}';directory=upgrade/'scoring/compression'/tag
        target_path=directory/'targets.npz';data_paths.add(target_path)
        with np.load(target_path,allow_pickle=False) as target:
            labels=sorted(k[4:] for k in target.files if k.startswith('ref_'))
            reference=[target['ref_'+label] for label in labels]
            physical=[target['cert_'+label] for label in labels]
            x=target['x'];block=target['block']
        assert np.array_equal(x,np.asarray(protocol['grid']))
        assert np.array_equal(block,np.asarray(protocol['block_assignment']))
        test=np.flatnonzero(np.isin(block,[2,4]))
        assert np.array_equal(test,np.asarray(protocol['test_nodes']))
        assert not set(test)&set(protocol['training_nodes'])
        assert not set(test)&set(protocol['validation_nodes'])
        assert len(x)==161 and len(reference)==2
        ref_physical=rrms(reference,physical,test)
        compare(ref_physical,summaries[tag]['reference_truncation_test_RRMS'])
        quality=max(float(np.max(np.linalg.norm(a-b,axis=1)/np.linalg.norm(b,axis=1))) for a,b in zip(reference,physical))
        compare(quality,summaries[tag]['reference_quality_max_node_error'])
        by_arm={arm:[] for arm in ['H','R','D','N','P']};physical_by_arm={arm:[] for arm in by_arm}
        for arm in by_arm:
            seeds=[None] if arm=='H' else protocol['initialization_seeds']
            for seed in seeds:
                identifier='H' if seed is None else f'{arm}_seed{seed}'
                pred_path=directory/f'{identifier}_predictions.npz';data_paths.add(pred_path)
                with np.load(pred_path,allow_pickle=False) as saved:
                    prediction=[saved['pred_'+label] for label in labels]
                rec=frozen[tag,arm,seed]
                compression=rrms(prediction,reference,test);total=rrms(prediction,physical,test)
                compare(compression,rec['test_RRMS']);compare(total,rec['total_physical_test_RRMS'])
                compare(ref_physical,rec['reference_truncation_test_RRMS'])
                for b in range(5):
                    idx=np.flatnonzero(block==b)
                    compare(rrms(prediction,reference,idx),rec['per_block'][str(b)]['reference_RRMS'])
                    compare(rrms(prediction,physical,idx),rec['per_block'][str(b)]['total_physical_RRMS'])
                for n,label in enumerate(labels):
                    compare(rrms([prediction[n]],[reference[n]],test),rec['per_channel_test_RRMS'][label])
                frame_path=upgrade/rec['frame_path'];data_paths.add(frame_path)
                assert sha(frame_path)==rec['frame_sha256']
                assert sha(pred_path)==rec['prediction_sha256']
                with np.load(frame_path,allow_pickle=False) as frame:
                    Q=frame['Q'];assert Q.shape==(48,mm+mp)
                    isometry=float(np.max(abs(Q.T@Q-np.eye(mm+mp))))
                    compare(isometry,rec['isometry_max']);frame_errors.append(isometry)
                    if 'P_minus' in frame.files:
                        minus=frame['P_minus'];plus=frame['P_plus']
                        compare(float(np.max(abs(minus@minus-minus))),rec['sea_idempotence_max'])
                        compare(float(np.max(abs(plus@plus-plus))),rec['particle_idempotence_max'])
                        compare(float(np.max(abs(minus@plus))),rec['sea_particle_orthogonality_max'])
                        assert np.max(abs(Q[:,:mm]-frame['Q_minus']))<1e-13
                        assert np.max(abs(Q[:,mm:]-frame['Q_plus']))<1e-13
                        assert np.max(abs(minus-Q[:,:mm]@Q[:,:mm].T))<1e-13
                        assert np.max(abs(plus-Q[:,mm:]@Q[:,mm:].T))<1e-13
                by_arm[arm].append(compression);physical_by_arm[arm].append(total)
                replays.append({'configuration':tag,'arm':arm,'seed':seed,'reference_RRMS':compression,'total_physical_RRMS':total})
        expected_means={'H':summaries[tag]['Hardy'],'R':summaries[tag]['Random_mean'],
          'D':summaries[tag]['Direct']['mean'],'N':summaries[tag]['Neural']['mean'],'P':summaries[tag]['Proxy_mean']}
        means={arm:float(np.mean(values)) for arm,values in by_arm.items()}
        for arm in means:compare(means[arm],expected_means[arm])
        physical_means={a:float(np.mean(v)) for a,v in physical_by_arm.items()}
        rank,level=side[2:].split('_')
        physical_table_row=(f'$SU({rank})_{level}$ $({mm},{mp})$ & '
          f'{ref_physical:.4f} & {physical_means["D"]:.4f} & {physical_means["N"]:.4f}')
        assert physical_table_row in physical_table_source
        conditions.append({'configuration':tag,'labels':labels,'grid_nodes':len(x),'training_nodes':len(protocol['training_nodes']),
          'validation_nodes':len(protocol['validation_nodes']),'test_nodes':len(test),'test_block_counts':{str(b):int(np.sum(block==b)) for b in [2,4]},
          'mean_reference_RRMS':means,'mean_total_physical_RRMS':physical_means,
          'physical_public_table_row_verified':physical_table_row,
          'reference_truncation_RRMS':ref_physical,'max_reference_node_physical_error':quality,
          'reference_quality_gate':quality<=protocol['reference_quality_tolerance'],
          'targets_sha256':sha(target_path),'H_predictions_sha256':sha(directory/'H_predictions.npz')})
    assert len(replays)==105 and len(frozen)==105
    result={'status':'PASS' if all(r['status']=='PASS' for r in manifests) else 'FAIL',
      'archive_root':str(base),'read_only_imported_releases':True,'production_imports_or_runners_executed':False,
      'verification':'Independent NumPy operations on frozen arrays only; protocol-defined test blocks2,4 and exact declared test indices.',
      'top_level_release_manifests':manifests,'manifest_verified_total':sum(r['verified_entries'] for r in manifests),
      'nested_historical_manifests':'Not treated as standalone release manifests. Their preserved working-copy bytes are covered by the full upgrade top-level8873-entry manifest.',
      'protocol_sha256':sha(protocol_path),'unrounded_tables_sha256':sha(tables_path),
      'physical_table_source_sha256':sha(physical_table_path),'physical_table_all_five_rows_match_to_four_decimals':True,
      'RRMS_definition':'sqrt(sum_channels_and_test_nodes |prediction-reference|^2 / sum_channels_and_test_nodes |reference|^2); sum both invariant-vector components before ratio.',
      'conditions':conditions,'saved_predictions_replayed':len(replays),'scalar_numeric_comparisons':len(differences),
      'maximum_stored_metric_absolute_difference':max(differences),'maximum_saved_frame_isometry_residual':max(frame_errors),
      'frame_and_prediction_digests_match_stored_records':True,'saved_data_paths_read':len(data_paths),
      'per_seed_replay':replays,
      'limits':'This verifies archived bytes, saved prediction/target scoring, complete five-start means, saved frame constraints and separately reported physical KZ-reference errors. It does not retrain, regenerate physical/KZ targets, or replay production networks.'}
    # Read-only portable checker; the archived audit JSON is preserved.
    print(json.dumps({k:v for k,v in result.items() if k not in ['per_seed_replay','conditions','top_level_release_manifests']},indent=2))
    print(json.dumps({'manifests':[(r['expected_entries'],r['verified_entries'],r['status']) for r in manifests],
      'H_RRMS':{r['configuration']:r['mean_reference_RRMS']['H'] for r in conditions}},indent=2))
    if result['status']!='PASS':raise SystemExit(1)

if __name__=='__main__':main()
