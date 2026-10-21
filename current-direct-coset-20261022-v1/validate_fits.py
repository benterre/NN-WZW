"""Fresh-position full current/stress bank for every frozen calibration start."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import json
import time
import numpy as np
from ensemble_adapter import sha
from run_study import DATA,freeze,jwrite
from population import PopulationBank
from direct_wzw_progress import progress_run


def main():
    p=freeze();fits=json.loads((DATA/'calibration/fits.json').read_text());out=DATA/'fresh_validation';out.mkdir(exist_ok=True)
    rows=[];arrays={};begin=time.perf_counter()
    jwrite(out/'stage_protocol.json',dict(protocol_sha256=p['protocol_sha256'],source_sha256=sha(__file__),
        fitted_source_sha256=sha(DATA/'calibration/fits.json'),bank='fresh',
        metric='Omega=I/104 after unchanged engineering factors; no fitting or tuning on fresh positions'))
    with progress_run('Current W/C: genuinely fresh calibration validation',
        'Higher-current and stress patterns evaluated at disjoint frozen positions',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task('Untuned fresh-position checks',total=len(fits),unit='fits') as task:
            for fit in fits:
                n,r,L=fit['name'],fit['regulator'],fit['L'];b=PopulationBank(n,r,0.,L,bank='fresh')
                zero=np.zeros(b.n_parameters);theta=np.array(fit['theta']);yc=b.evaluate();y=b.evaluate(theta)
                low=PopulationBank(n,r,0.,L,bank='fresh',order=24)
                _,d0=b.evaluate(np.array(fit['initial_theta']),jacobian=True);_,d1=b.evaluate(theta,jacobian=True)
                a0=d0/np.sqrt(104);a1=d1/np.sqrt(104)
                row=dict(name=n,regulator=r,L=L,start=fit['start'],
                    canonical_RMS=float(np.linalg.norm(yc-b.reference)/np.sqrt(104)),
                    calibrated_RMS=float(np.linalg.norm(y-b.reference)/np.sqrt(104)),
                    calibrated_order_change_RMS=float(np.linalg.norm(y-low.evaluate(theta))/np.sqrt(104)),
                    canonical_families=b.sector_errors(yc),calibrated_families=b.sector_errors(y),
                    relative_fresh_kernel_drift=float(np.linalg.norm(a1@a1.T-a0@a0.T)/np.linalg.norm(a0@a0.T)),
                    active_box_coordinates=int(np.sum(abs(theta)>.3-1e-10)))
                key=f'{n}_{r}_L{L}_start{fit["start"]}'
                arrays[key+'_canonical']=yc;arrays[key+'_calibrated']=y;arrays[key+'_reference']=b.reference
                rows.append(row);task.advance()
    jwrite(out/'results.json',rows);np.savez_compressed(out/'arrays.npz',**arrays)
    jwrite(out/'lifecycle.json',dict(seconds=time.perf_counter()-begin,relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=='__main__':main()
