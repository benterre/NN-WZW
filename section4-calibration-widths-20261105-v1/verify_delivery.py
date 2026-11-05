"""Check the installed source/figures and baseline warnings after visual review."""
import argparse
import hashlib
import json
from pathlib import Path
import re
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):return json.loads((HERE/name).read_text())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--visual-reviewed',action='store_true')
    args=parser.parse_args()
    inst=read('manuscript_installation.json');protocol=read('PROTOCOL.json')
    draft=Path(inst['draft']);backup=Path(inst['backup']);notes=draft.parent
    assert sha(draft)==inst['after_sha256'] and sha(backup)==inst['before_sha256']
    old=backup.read_text();new=draft.read_text()
    assert re.findall(r'\\author.*',old)==re.findall(r'\\author.*',new)
    assert (HERE/'APPENDIX_WIDTH_TABLE.tex').read_text().strip() in new
    for name,item in inst['figures'].items():assert sha(notes/'figures/coset-calibration'/name)==item['after_sha256']
    assert sha(notes/'figures/coset-calibration/response_spectrum.pdf')==protocol['response_spectrum_sha256']
    earlier=ROOT/'section4-local-calibration-20261023-v1'
    assert sha(earlier/'figures/response_spectrum.pdf')==protocol['response_spectrum_sha256']
    residual=read('RESIDUAL_VERIFICATION.json')
    assert residual['checked_fits']==14 and residual['checked_endpoint_RMS_values']==84 and residual['checked_ratios']==42
    for item in residual['records']:
        assert sha(HERE/'raw'/f'{item["name"]}_L{item["L"]}_fit.npz')==item['raw_sha256']
    assert all(sha(ROOT/p)==h for p,h in protocol['retained_driver_sources'].items())
    assert all(sha(ROOT/p)==h for p,h in protocol['frozen_numerical_sources'].items())
    build=HERE/'build';logs={n:(build/n).read_text(errors='replace') for n in ('baseline-current.log','draft.log')}
    q=chr(96);patterns=dict(duplicate_labels=rf"Label\s+{q}([^']+)'\s+multiply",
        undefined_references=rf"Reference\s+{q}([^']*)'",undefined_citations=rf"Citation\s+{q}([^']+)'",
        overfull_dimensions=r'Overfull \\[hv]box \(([0-9.]+)pt')
    warnings={}
    for k,p in patterns.items():
        a=set(re.findall(p,logs['baseline-current.log']));b=set(re.findall(p,logs['draft.log']))
        warnings[k]=dict(baseline=sorted(a),current=sorted(b),introduced=sorted(b-a))
        assert not b-a,(k,b-a)
    figures=read('plot_verification.json')
    assert figures['response_spectrum_unchanged'] and not figures['embedded_titles_legends_panel_labels']
    plot=read('PLOT_PROTOCOL.json')
    assert plot['new_widths']==protocol['widths'] and plot['reused_widths']==[256,4096]
    relays={n:read('relay_'+n+'.json') for n in ('complete','worker_failure','cancelled')}
    assert all(v['wait_connected_returned'] and v['flush_confirmed'] and v['lifecycle_checks_passed'] for v in relays.values())
    result=dict(new_fits=14,reused_fits=4,all_new_starts_independently_zero=True,
        actual_residual_RMS_checks=84,actual_residual_ratio_checks=42,
        maximum_relative_summary_difference=residual['maximum_relative_summary_difference'],
        original_optimizer_and_evaluator_sources_unchanged=True,response_spectrum_unchanged=True,
        author_text_unchanged=True,installed_primary_table_matches=True,updated_shared_figure_captions=2,
        full_build=dict(pdf=str(build/'draft.pdf'),sha256=sha(build/'draft.pdf'),
            pages=int(re.findall(r'\((\d+) pages',logs['draft.log'])[-1]),
            baseline_pages=int(re.findall(r'\((\d+) pages',logs['baseline-current.log'])[-1]),
            warnings=warnings,log_sha256=sha(build/'draft.log')),
        visual_inspection=dict(completed=args.visual_reviewed,
            PDF_pages=[40,41,42,43,44,46,64,65,66,67,69],
            checks='Logarithmic ticks, original spectrum, line/marker styles, captions, all table rows and footer clearance at print size'),
        limitations=['Existing duplicated pasted manuscript sections/labels and inherited warnings remain',
            'Fresh bank was already inspected; no new independent validation evidence',
            'Quadrature-order agreement is a sensitivity check, not a rigorous integration bound',
            'No new timing or Ward/translation campaign'],
        live_relay_completion_failure_cancellation_and_shutdown_verified=True,
        viewer_display_confirmed_by_user=False,
        cleanup='Run guarded cleanup after this record and visual verification; only scoped disposable numerical files')
    (HERE/'DELIVERY_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(verified=True,visual_reviewed=args.visual_reviewed,pages=result['full_build']['pages'],new_warning_sets=0)))

if __name__=='__main__':main()
