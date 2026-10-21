"""Separate higher-current continuum contractions for the modified control."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import numpy as np
from ensemble_adapter import models,engineering_factor,sha
from models import numeric_model
from freefields import Wick
from covariance_matched_control import make_wrong
from run_study import DATA,jwrite
from direct_wzw_progress import progress_run
from descendants import DerivedModes


def main():
    canonical=numeric_model(models()['C']);modified=make_wrong(canonical,.1)
    positions=(1.3+.1j,.3+.05j,-.2-.1j,-.7+.14j);rows=[];closure={}
    patterns=[('J1','J2','J3'),('J1','J1','J3','J3')]
    with progress_run('Current W/C: continuum higher-current negative control',
        'Independent current contractions of the unchanged current-parent mixing control',close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task('Existing affine-closure diagnostic',total=2,unit='readouts') as task:
            for name,model in [('canonical',canonical),('modified',modified)]:
                instance=DerivedModes.__new__(DerivedModes)
                try:
                    instance.__init__(model['currents']);passed=True;reason=None
                except ValueError as error:passed=False;reason=str(error)
                closure[name]=dict(passed=passed,reason=reason,
                    maximum_coefficient_residual_seen_before_refusal=instance.closure_residual,
                    scope='existing diagnostic stops on first failure; this is not a maximum over all refused OPEs')
                task.advance()
        with reporter.task('Continuum higher-current distinctions',total=2,unit='patterns') as task:
            for pattern in patterns:
                values={}
                for name,model in [('canonical',canonical),('modified',modified)]:
                    operators=[model['currents'][int(k[1:])-1] for k in pattern]
                    value=Wick().moment(operators,positions[:len(pattern)])*engineering_factor(pattern,positions)
                    values[name]=value
                delta=values['modified']-values['canonical']
                rows.append(dict(pattern=pattern,canonical=values['canonical'],modified=values['modified'],
                    difference=delta,absolute_difference=abs(delta)));task.advance()
    jwrite(DATA/'physics_controls/wrong_continuum_higher.json',dict(source_sha256=sha(__file__),
        positions=np.array(positions),angle=.1,results=rows,affine_closure=closure,
        relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=='__main__':main()
