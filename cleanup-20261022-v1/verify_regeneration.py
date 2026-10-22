"""Small CPU check of cache-free design/readout regeneration after cleanup."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ENGINE=ROOT/'width-alpha-analysis/reciprocal-coset-analysis'
sys.path[:0]=[str(ROOT),str(ENGINE),str(ENGINE.parent)]
from direct_wzw_progress import progress_run
from figure_studio.tt_biphase import configuration,regenerate_grids,regenerate_tt,compiled_tt,CAMPAIGN
from dag_engine import compile_dag,evaluate_dag
from radial_cache import CachedRadialEvaluator


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before-cleanup',action='store_true')
    args=parser.parse_args();here=Path(__file__).resolve().parent
    protocol=json.loads((CAMPAIGN/'protocol.json').read_text());checks=[]
    with progress_run('NN-WZW: cache-free regeneration check',
        'Seeded positions and current readouts; small finite-annulus CPU evaluation',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task('Reproduce frozen design arrays',total=1,unit='designs') as task:
            arrays=regenerate_grids(protocol)
            hashes={name:digest(value) for name,value in arrays.items()}
            if args.before_cleanup:
                with np.load(CAMPAIGN/'grids.npz') as saved:
                    for name,value in arrays.items():np.testing.assert_array_equal(value,saved[name])
                (here/'regeneration_recipe.json').write_text(json.dumps(dict(
                    seed=protocol['seed'],array_sha256=hashes,
                    recipe='original campaign uniform-area seed and integer log-gap grid; exact equality checked before deletion',
                    campaign_protocol='width-alpha-analysis/reciprocal-coset-analysis/section4_full_exp_sweep_20261019_v1/protocol.json'),indent=2)+'\n')
            else:
                wanted=json.loads((here/'regeneration_recipe.json').read_text())['array_sha256']
                assert hashes==wanted
                configuration.cache_clear()
                actual=configuration()[1]
                assert {k:digest(v) for k,v in actual.items()}==wanted
            task.advance()
        with reporter.task('Recompile current shared TT readouts',total=2,unit='models') as task:
            old=compiled_tt('shared') if args.before_cleanup else None
            for i,name in enumerate(('A23','B23')):
                start=time.perf_counter();fresh=regenerate_tt(name,'shared')
                if old:
                    assert fresh[0].expression==old[i][0].expression
                    assert fresh[1:]==old[i][1:]
                else:
                    compiled_tt.cache_clear();actual=compiled_tt('shared')[i]
                    assert fresh[0].expression==actual[0].expression
                # A safe small numerical workload through the actual current evaluator.
                evaluator=CachedRadialEvaluator([0.,.5],arrays['disk_primary'][0],
                    ir=.01,uv=3.,epsilon=.2,regulator='symmetric',order=16,max_cache_bytes=8*1024**2)
                values,_=evaluate_dag(compile_dag(fresh[0]),evaluator)
                assert np.isfinite(values).all()
                checks.append(dict(model=name,degree=fresh[2],seconds=time.perf_counter()-start,
                    finite_coefficients=True,canonical_products=len(fresh[0].expression)))
                task.advance()
    print(json.dumps(dict(before_cleanup=args.before_cleanup,checks=checks,
        relay_connected=connected,relay_flush_ok=reporter.flush_ok,viewer_confirmed=False),indent=2))


if __name__=='__main__':main()
