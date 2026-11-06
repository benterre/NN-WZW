"""Check source/results/build provenance; visual review is an explicit human step."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):return json.loads((HERE/name).read_text())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--visual-pages',nargs='+',type=int)
    parser.add_argument('--after-cleanup',action='store_true')
    args=parser.parse_args()
    inst=read('manuscript_installation.json');p=read('PROTOCOL.json')
    draft=Path(inst['draft']);backup=Path(inst['backup']);notes=draft.parent
    assert sha(draft)==inst['after_sha256'] and sha(backup)==inst['before_sha256']
    old=backup.read_text();new=draft.read_text()
    assert re.findall(r'\\author.*',old)==re.findall(r'\\author.*',new)
    assert (HERE/'APPENDIX_TABLES.tex').read_text().strip() in new
    assert inst['changed_ratio_captions']==3
    assert not re.search(r'seven.width|fourteen|tab:app_local_fit_held|tab:app_local_validation',new)
    conclusion='Two neural presentations can reproduce the same limiting physical current theory while having different finite approximation spaces, conditioning, higher-moment fluctuations, and computational costs. Those differences depend on the regulator, width, spectral law, calibration metric, and estimator.'
    assert new.count(conclusion)==old.count(conclusion)
    for n,item in inst['figures'].items():assert sha(notes/'figures/coset-calibration'/n)==item['after_sha256']
    assert sha(notes/'figures/coset-calibration/response_spectrum.pdf')==p['response_spectrum_sha256']
    assert sha(ROOT/'section4-local-calibration-20261023-v1/figures/response_spectrum.pdf')==p['response_spectrum_sha256']
    grid=np.unique(np.rint(np.geomspace(1,1000000,301)).astype(np.int64))
    assert grid.tolist()==p['widths'] and len(grid)==255
    assert hashlib.sha256(grid.astype('<i8').tobytes()).hexdigest()==p['width_grid_sha256']
    assert not p['old_results_imported'] and not p['old_anchors_appended']
    rows=read('RESULTS.json');residual=read('RESIDUAL_VERIFICATION.json')
    assert len(rows)==510 and {(r['name'],r['L']) for r in rows}=={(n,int(L)) for n in ('W','C') for L in grid}
    assert all(all(v==0 for v in r['initial_theta']) and not r['width_warm_start'] for r in rows)
    assert (residual['checked_fits'],residual['checked_endpoint_RMS_values'],residual['checked_ratios'])==(510,3060,1530)
    if not args.after_cleanup:
        for r in residual['records']:
            assert sha(HERE/'raw'/f'{r["name"]}_L{r["L"]}_fit.npz')==r['raw_sha256']
    else:
        assert (HERE/'RAW_DATA_DELETION.json').exists() and not (HERE/'raw').exists()
    for group in ('retained_driver_sources','frozen_numerical_sources'):
        assert all(sha(ROOT/k)==h for k,h in p[group].items())
    assert all(r['values_bitwise_equal'] and r['jacobians_bitwise_equal'] for r in read('CACHE_VERIFICATION.json'))
    assert read('fit_execution.json')['source_sha256']==sha(HERE/'run_grid.py')
    plot=read('PLOT_VERIFICATION.json')
    assert not plot['markers'] and plot['line_styles']==dict(F='solid',V='dashed')
    assert not plot['embedded_titles_legends_panel_letters'] and plot['response_spectrum_unchanged']
    assert plot['results_sha256']==sha(HERE/'RESULTS.json') and all(s['evaluated_points']==255 for s in plot['series'])
    build=HERE/'build'
    logs={n:(build/n).read_text(errors='replace') for n in ('baseline-current.log','draft.log')}
    q=chr(96)
    patterns=dict(duplicate_labels=rf"Label\s+{q}([^']+)'\s+multiply",
        undefined_references=rf"Reference\s+{q}([^']*)'",undefined_citations=rf"Citation\s+{q}([^']+)'",
        overfull_dimensions=r'Overfull \\[hv]box \(([0-9.]+)pt')
    warnings={}
    for k,pattern in patterns.items():
        a=set(re.findall(pattern,logs['baseline-current.log']));b=set(re.findall(pattern,logs['draft.log']))
        warnings[k]=dict(baseline=sorted(a),current=sorted(b),introduced=sorted(b-a))
        assert not b-a,(k,b-a)
    relays={n:read('relay_'+n+'.json') for n in ('complete','worker_failure','cancelled')}
    assert all(v['wait_connected_returned'] and v['flush_confirmed'] and v['lifecycle_checks_passed'] for v in relays.values())
    assert all(read(n)['relay_connected'] and read(n)['relay_flush_ok'] for n in ('smoke_execution.json','integrals_execution.json','check-cache_execution.json','fit_execution.json','PLOT_VERIFICATION.json'))
    visual_pages=args.visual_pages or (read('DELIVERY_VERIFICATION.json')['visual_inspection']['PDF_pages'] if args.after_cleanup else [])
    assert all((build/f'page-{i}.png').exists() for i in visual_pages)
    report=dict(unique_widths=255,new_fits=510,reused_fits=0,old_anchors_appended=False,
        starts_independently_zero=True,endpoint_RMS_checks=3060,ratio_checks=1530,
        maximum_relative_summary_difference=residual['maximum_relative_summary_difference'],
        source_compatibility_verified=True,coefficient_reuse_bitwise_verified=True,response_spectrum_unchanged=True,
        authors_unchanged=True,concluding_paragraph_unchanged=True,shared_ratio_captions_updated=3,markers=False,
        full_build=dict(pdf=str(build/'draft.pdf'),sha256=sha(build/'draft.pdf'),
            pages=int(re.findall(r'\((\d+) pages',logs['draft.log'])[-1]),
            baseline_pages=int(re.findall(r'\((\d+) pages',logs['baseline-current.log'])[-1]),
            warnings=warnings,log_sha256=sha(build/'draft.log')),
        visual_inspection=dict(completed=bool(visual_pages),PDF_pages=visual_pages,
            checks='Read new numerical claims, all three figure placements/captions, two appendix tables, and provenance at print size; axes/styles/one reference/no markers verified'),
        relay_connection_lifecycle_failure_cancellation_shutdown_verified=True,viewer_display_confirmed_by_user=False,
        raw_file_hashes_checked_before_cleanup=not args.after_cleanup or read('DELIVERY_VERIFICATION.json')['raw_file_hashes_checked_before_cleanup'],
        cleanup_verified=args.after_cleanup,
        limitations=['Validation bank previously inspected; repeated evaluation is not new independent evidence',
            'Fixed-gain quadrature-order sensitivity is not a rigorous total-error bound',
            'Existing duplicated draft sections/labels, inherited unresolved references/citations and overfull dimensions remain',
            'No new spectrum, Gaussian/grid, estimator, timing or Ward/translation campaign'])
    (HERE/'DELIVERY_VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(verified=True,pages=report['full_build']['pages'],visual_pages=visual_pages,new_warning_sets=0,cleanup=args.after_cleanup)))

if __name__=='__main__':main()
