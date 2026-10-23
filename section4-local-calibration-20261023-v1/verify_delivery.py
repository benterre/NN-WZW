"""Audit actual disposable results and the full build before the scoped cleanup."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from install_manuscript import FINAL
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(name):return json.loads((HERE/name).read_text())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--visual-reviewed',action='store_true')
    args=p.parse_args()
    protocol=read('PROTOCOL.json');response=read('response_summary.json')
    arrays=np.load(HERE/'raw/response_arrays.npz')
    checks={}
    for case in response:
        label=case['case'];checks[label]={}
        for n,row in case['models'].items():
            d=arrays[f'{label}_{n}_D'];dl=arrays[f'{label}_{n}_D24']
            assert d.shape==(104,2 if n=='W' else 20)
            s=np.linalg.svd(d/np.sqrt(104),compute_uv=False)
            assert np.allclose(s,row['singular_values'],rtol=1e-10,atol=1e-11)
            err=np.linalg.norm((d-dl)/np.sqrt(104),2)
            threshold=max(1e-9,1e-9*s[0],10*err)
            assert abs(threshold-row['rank_threshold'])<1e-12
            rank=int(np.sum(s>threshold));assert rank==row['rank']
            cond=(s[0]/s[rank-1])**2
            assert np.isclose(cond,row['condition_number'],rtol=1e-9)
            assert max(r['relative_error'] for r in row['finite_difference'])<1e-6
            checks[label][n]=dict(rank=rank,threshold=threshold,condition_H=cond,order_difference=err)
    from reproduce import bank
    calibration=[]
    for row in read('calibration_summary.json'):
        n,L=row['name'],row['L'];raw=np.load(HERE/'raw'/f'{n}_L{L}_fit.npz')
        theta=raw['theta'];tr=raw['trajectory']
        assert len(tr)==25 and np.all(np.diff(tr[:,1])<=1e-12*np.maximum(tr[:-1,1],1))
        assert np.max(abs(theta))<=.3+1e-12
        b=bank(n,L);fresh=bank(n,L,'fresh')
        assert np.allclose(b.evaluate(theta),raw['outputs'][-1],rtol=1e-12,atol=1e-8)
        vf=fresh.evaluate(theta)
        assert np.allclose(vf,raw['validation_after'],rtol=1e-12,atol=1e-8)
        val=float(np.linalg.norm(vf-fresh.reference)/np.sqrt(104))
        assert np.isclose(val,row['validation_RMS'],rtol=1e-12)
        calibration.append(dict(name=n,L=L,loss_monotone=True,validation_RMS=val,fit_ratio=row['fit_ratio'],validation_ratio=row['validation_ratio']))
    sampling=read('sampling_summary.json')
    for n in ('W','C'):
        rows=[r for r in sampling['estimators'] if r['name']==n]
        assert max(np.linalg.norm(np.array(r['mean'])-rows[0]['mean']) for r in rows)<1e-10
        for r in rows:
            cov=np.array(r['covariance'])
            assert np.min(np.linalg.eigvalsh(cov))>=-1e-10
            assert np.isclose(r['integrated_RMS_SE'],np.sqrt(np.trace(cov)/(2*4096)),rtol=1e-12)
    assert abs(sampling['residual_variance_ratio']-81)<1e-8
    install=read('manuscript_installation.json');draft=Path(install['draft']);notes=draft.parent
    assert sha(draft)==install['draft_sha256']
    for name,r in install['files'].items():
        assert sha(notes/name)==r['after_sha256'] and sha(Path(r['backup']))==r['before_sha256']
    for name,h in install['preserved_mechanism_figures'].items():assert sha(notes/'figures/coset-stress'/name)==h
    wrapper=(notes/'coset-stress-section4.tex').read_text()
    assert wrapper.count(FINAL)==1 and wrapper.rstrip().endswith(FINAL)
    assert 'The broader comparison makes these qualifications concrete.' not in wrapper
    assert 'coset-calibration-section4.tex' in wrapper
    build=HERE/'build'
    logs={name:(build/name).read_text(errors='replace') for name in ('draft.log','baseline-current.log')}
    q=chr(96)
    patterns=dict(duplicate_labels=rf"Label\s+{q}([^']+)'\s+multiply",undefined_references=rf"Reference\s+{q}([^']*)'",
        undefined_citations=rf"Citation\s+{q}([^']+)'")
    warnings={}
    for name,pat in patterns.items():
        before=set(re.findall(pat,logs['baseline-current.log']));after=set(re.findall(pat,logs['draft.log']))
        warnings[name]=dict(baseline=sorted(before),current=sorted(after),introduced=sorted(after-before))
        assert not after-before
    pat=r'Overfull \\[hv]box \(([0-9.]+)pt'
    before=re.findall(pat,logs['baseline-current.log']);after=re.findall(pat,logs['draft.log'])
    assert sorted(before)==sorted(after)
    assert "Difference (2) between bookmark levels" not in logs['draft.log']
    labels=['sec:local_calibration_dependence','app:local_calibration','fig:local_calibration',
        'fig:calibration_resources','eq:local_rank_threshold','eq:local_calibration_response','eq:cartan_bias_variance']
    aux=(build/'draft.aux').read_text()
    assert all(r'\newlabel{'+k+'}' in aux for k in labels)
    for label in labels:assert label not in warnings['undefined_references']['current']
    result=dict(source_compatibility_all_pass=all(x['manifest_match'] and x['commit_match'] for x in protocol['adapter_sources']),
        geometry=checks,calibration=calibration,sampling_same_finite_means=True,residual_variance_ratio=sampling['residual_variance_ratio'],
        continuum_reference_scope='Independent contractions at the 13-pattern/four-configuration bank; not a proof of complete-theory equivalence',
        full_raw_or_104_coordinate_covariance_measured=False,timings='reused completed campaign, no new benchmarking',
        final_paragraph_exact_once=True,draft_and_authors_unchanged=True,mechanism_figures_preserved=True,
        full_build=dict(pdf=str(build/'draft.pdf'),sha256=sha(build/'draft.pdf'),
            pages=int(re.findall(r'\((\d+) pages',logs['draft.log'])[-1]),
            baseline_pages=int(re.findall(r'\((\d+) pages',logs['baseline-current.log'])[-1]),
            warnings=warnings,overfull_dimensions_unchanged=after,new_labels_resolved=labels,
            log_sha256=sha(build/'draft.log')),
        visual_inspection=dict(completed=args.visual_reviewed,PDF_pages=[35,36,37,38,39,49,50,51,52,53],
            scope='Two new two-panel figures, affected main/appendix text, preserved stress panel and exact final synthesis at final print size'),
        data_scope='Audit executed before raw-array/trajectory/compiled-cache deletion; rerun reproduction before this audit after cleanup.')
    (HERE/'DELIVERY_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(verified=True,visual_reviewed=args.visual_reviewed,new_undefined_warnings=0,pages=result['full_build']['pages'])))

if __name__=='__main__':main()
