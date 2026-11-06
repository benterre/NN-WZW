"""Verify all saved F/H/V endpoint residual norms before disposable-array cleanup."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from direct_wzw_progress import progress_run
def read(name):return json.loads((HERE/name).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    protocol=read('PROTOCOL.json');rows=read('RESULTS.json')
    cells=2*len(protocol['widths'])
    assert len(protocol['widths'])==255 and cells==510
    assert len(rows)==cells and {(r['name'],r['L']) for r in rows}=={(n,L) for n in ('W','C') for L in protocol['widths']}
    records=[];maximum_relative=0.
    with progress_run('Verify calibration width results','Residual-level RMS and original loss checks',close_timeout=5) as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Audit saved finite-law residuals',total=cells,unit='fits') as task:
            for row in rows:
                p=HERE/'raw'/f'{row["name"]}_L{row["L"]}_fit.npz'
                with np.load(p) as d:
                    assert np.count_nonzero(d['initial_theta'])==0
                    assert np.array_equal(d['theta'],row['theta'])
                    assert np.max(abs(d['theta']))<=.3+1e-12 and not row['width_warm_start']
                    tr=d['trajectory'];outputs=d['historical_outputs'];ref=d['historical_reference']
                    assert np.allclose(outputs[0]-ref,d['historical_before'],rtol=1e-13,atol=1e-12)
                    assert np.allclose(outputs[-1]-ref,d['historical_after'],rtol=1e-13,atol=1e-12)
                    verified={}
                    for label,mask,kind in [('F',protocol['train_real'],'historical'),('H',protocol['held_real'],'historical'),('V',protocol['validation_real'],'fresh')]:
                        before=np.sqrt(np.sum(d[kind+'_before'][mask]**2)/len(mask))
                        after=np.sqrt(np.sum(d[kind+'_after'][mask]**2)/len(mask))
                        ratio=after/before
                        m=row['metrics'][label]
                        relative=max(abs(float(before)/m['before']-1),abs(float(after)/m['after']-1),abs(float(ratio)/m['ratio']-1))
                        assert relative<1e-12
                        maximum_relative=max(maximum_relative,relative)
                        verified[label]=dict(before=float(before),after=float(after),ratio=float(ratio),relative_summary_difference=relative)
                    m=protocol['train_real'];r0=d['historical_before'][m];r1=d['historical_after'][m]
                    loss0=.5*np.dot(r0,r0)/104
                    loss1=.5*np.dot(r1,r1)/104+.5e-6*np.dot(d['theta'],d['theta'])
                    assert np.isclose(loss0,tr[0,1],rtol=1e-12) and np.isclose(loss1,tr[-1,1],rtol=1e-12)
                    assert np.all(np.diff(tr[:,1])<=1e-12*np.maximum(1.,tr[:-1,1]))
                    assert len(tr)<=25 and tr[-1,0]==row['iterations']
                    records.append(dict(name=row['name'],L=row['L'],metrics=verified,initial_zero_verified=True,
                        loss_convention_verified=True,status=row['status'],raw_sha256=sha(p)))
                task.advance()
    spectrum=ROOT/'section4-local-calibration-20261023-v1/figures/response_spectrum.pdf'
    assert sha(spectrum)==protocol['response_spectrum_sha256']
    result=dict(checked_fits=cells,checked_endpoint_RMS_values=6*cells,checked_ratios=3*cells,records=records,
        maximum_relative_summary_difference=maximum_relative,response_spectrum_unchanged=True,
        source_hashes_unchanged=all(sha(ROOT/p)==h for p,h in protocol['retained_driver_sources'].items()),
        numerical_core_hashes_unchanged=all(sha(ROOT/p)==h for p,h in protocol['frozen_numerical_sources'].items()),
        relay_connected=connected,relay_flush_ok=run.flush_ok,
        width_selection='Exactly255 unique rounded log-grid widths; all510 fits new; no old results imported or anchors appended',
        validation='Previously inspected frozen bank, not a newly independent sample')
    assert result['source_hashes_unchanged'] and result['numerical_core_hashes_unchanged']
    (HERE/'RESIDUAL_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(verified=True,endpoint_norms=6*cells,ratios=3*cells,max_relative_difference=maximum_relative)))

if __name__=='__main__':main()
