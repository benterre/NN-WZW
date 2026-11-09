"""After actual figure inspection, verify delivered rows, source hashes and manifests."""
from common import *
import argparse
import export_results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--visual-reviewed',action='store_true')
    args=parser.parse_args()
    with progress_run('R3 alpha0 delivery checks','CSV/JSON consistency, protected sources and retained manifest',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task('Verify full result tables and manuscript protection',total=1,unit='checks') as task:
            verification=export_results.validate()
            with (HERE/'sampling.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
            expected={(r['name'],r['L'],r['estimator']):r for r in read('sampling.json')}
            assert len(rows)==1530
            for r in rows:
                actual=expected[r['name'],int(r['L']),r['estimator']]
                assert set(r)==set(actual)
                for k,v in r.items():
                    if k in ('name','estimator'):assert v==actual[k]
                    elif isinstance(actual[k],bool):assert v==str(actual[k])
                    else:assert float(v)==float(actual[k]),k
            with (HERE/'timing_workers.csv').open(newline='',encoding='utf-8') as f:timings=list(csv.DictReader(f))
            assert len(timings)==18
            for r in timings:
                item=next(t for t in read('timing_workers.json') if t['name']==r['name'] and t['L']==int(r['L']) and t['rep']==int(r['rep']))
                for k in ('full_calculation_seconds','changing_parameters_seconds','fixed_parameters_seconds'):
                    assert float(r[k])==item[k]
            for n in ('timing_summary','timing_ratios','sampling_extrema'):
                with (HERE/(n+'.csv')).open(newline='',encoding='utf-8') as f:assert len(list(csv.DictReader(f)))==len(read(n+'.json'))
            plot=read('PLOT_VERIFICATION.json')
            assert not plot['embedded_titles'] and not plot['embedded_legends'] and not plot['embedded_panel_letters']
            assert all(sha(HERE/name)==value for name,value in plot['files'].items())
            assert all(read('relay_'+n+'.json')['passed'] for n in ('complete','worker_failure','cancelled'))
            execution_files=('full_execution.json',) if (HERE/'full_execution.json').exists() else ('sampling_execution.json','timing_first_worker_execution.json','timing_execution.json','export_execution.json')
            assert all(read(n)['relay_connected'] and read(n)['relay_flush_ok'] for n in execution_files)
            task.advance()
    write('DELIVERY_VERIFICATION.json',dict(**verification,CSV_matches_JSON_exactly=True,visual_inspection_completed=args.visual_reviewed,
        inspected=['native350dpi PNGs','PDFs rendered by Poppler at print scale'],
        source_and_geometry_checks='Unchanged finite law, saved255 widths, exact covariance identity, finite means and independent MSE decomposition',
        relay_connected=connected,relay_flush_ok=reporter.flush_ok,viewer_display_confirmed=False,
        limitations=['Population means and integrated covariances; no4096-network simulation per width',
            'Moment integration sensitivity is not a rigorous tail bound','Three timing repeats yield observed ranges, not confidence intervals',
            'OS cache, affinity, boost and unrelated services are not fully controlled']))
    # Freeze all retained files, excluding this self-referential manifest and
    # disposable output. Historical numerical sources are also fingerprinted.
    files=[]
    for path in sorted(HERE.rglob('*')):
        rel=path.relative_to(HERE)
        if not path.is_file() or set(rel.parts)&{'scratch','build','__pycache__'} or path.name in ('SOURCE_MANIFEST.json','PROTECTED_FILES.json'):continue
        files.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path)))
    dependencies={k:v for group in ('source_numerical','source_drivers') for k,v in read('PROTOCOL.json')[group].items()}
    for module in ('conditional_curves','raw_forward_audit','spectral','pair_block_graph','continuum_checks'):
        imported=__import__(module);path=Path(imported.__file__)
        dependencies[str(path.relative_to(ROOT))]=sha(path)
    write('SOURCE_MANIFEST.json',dict(retained_files=files,dependencies=dependencies,
        local_only_protected_source_snapshot_sha256=sha(HERE/'PROTECTED_FILES.json'),
        scope='Requested full CSV/JSON results, source, protocol, figures and verification; disposable status and bytecode excluded'))
    print(json.dumps(dict(verified=True,sampling_rows=1530,timing_workers=18,visual_reviewed=args.visual_reviewed)))
if __name__=='__main__':main()
