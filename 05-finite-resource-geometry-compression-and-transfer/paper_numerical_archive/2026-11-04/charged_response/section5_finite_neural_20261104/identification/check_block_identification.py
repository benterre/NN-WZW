"""Falsification checks: preparation rank is not KZ-block identification.

Tests the actual unwhitened nonlocal finite-neural probes, holding probe points
and coefficients fixed while moving the second positive insertion. No KZ values
are used to construct a probe or a response.
"""
from pathlib import Path
import json
import numpy as np
from native_channel_duality import source_response
import finite_probe as F

ROOT=Path(__file__).resolve().parent
R0A=np.diag([.1,-.3]);R1A=np.array([[-.2,.2],[.4,0.]])
R0B=np.diag([-4/15,2/15]);R1B=np.array([[-2/15,.4],[.2,-1/3]])

def response(pool,x):
    return source_response(pool,[0.,x,1.,1.6+.2j])

def discriminant(m):
    return np.trace(m)**2-4*np.linalg.det(m)

def fixture():
    rows=[];step=2e-5
    for L in [4,16,64]:
        pool=F.sample_frequencies(L,704100+L)
        for x in [.17,.37,.63,.83]:
            m=response(pool,x)
            dx=(response(pool,x+step)-response(pool,x-step))/(2*step)
            dy=(response(pool,x+1j*step)-response(pool,x-1j*step))/(2*step)
            dz=(dx-1j*dy)/2;dbar=(dx+1j*dy)/2
            # Bare blocks must be holomorphic; scalar coordinate changes of
            # channel basis cannot remove a nonzero antiholomorphic derivative.
            nonhol=float(np.linalg.norm(dbar)/max(np.linalg.norm(dz)+np.linalg.norm(dbar),1e-30))
            current=dx@np.linalg.inv(m)
            # Actual finite four-point geometry (0,x,1,w), not (0,x,1,infinity).
            w=1.6+.2j
            chi=x*(1-w)/(x-w)
            derivative=w*(w-1)/(x-w)**2
            da=discriminant(derivative*(R0A/chi+R1A/(chi-1)))
            db=discriminant(derivative*(R0B/chi+R1B/(chi-1)))
            actual=discriminant(current)
            bar_connection=dbar@np.linalg.inv(m)
            bar_tracefree=bar_connection-np.eye(2)*np.trace(bar_connection)/2
            rows.append(dict(L=L,x=x,response_condition=float(np.linalg.cond(m)),
                             normalized_antiholomorphic_derivative=nonhol,
                             tracefree_antiholomorphic_connection_norm=float(np.linalg.norm(bar_tracefree)),
                             real_path_connection_discriminant=[float(actual.real),float(actual.imag)],
                             actual_cross_ratio=[float(chi.real),float(chi.imag)],
                             SU2_KZ_discriminant=[float(da.real),float(da.imag)],SU3_KZ_discriminant=[float(db.real),float(db.imag)],
                             SU2_relative_discriminant_difference=float(abs(actual-da)/max(abs(da),1e-30)),
                             SU3_relative_discriminant_difference=float(abs(actual-db)/max(abs(db),1e-30))))
    assert all(r['normalized_antiholomorphic_derivative']>1e-3 for r in rows)
    record=dict(status='FINITE_NEURAL_PREPARATION_RANK_DOES_NOT_IDENTIFY_INDIVIDUAL_KZ_BLOCKS',
                interpretation='The explicit rank-two parent probes are nonholomorphic at finite width/regulator. Their real-path connection eigenvalue-gap invariant also differs from both individual KZ systems. This does not exclude a controlled large-width/regulator limit or more elaborate sector-separating probes.',
                exact_scope='these raw selected finite-neural charged response matrices; no calibration/fitting to KZ outputs',
                allowed_constant_changes='connection discriminant is invariant under constant channel similarity and addition of a scalar connection; the tracefree antiholomorphic connection also cannot be removed by a common scalar spectator. KZ comparison uses the actual complex fourpoint crossratio and its derivative.',
                correction_record='Supersedes the preliminary diagnostic that compared the moving insertion coordinate directly to canonical crossratio. That preliminary comparison was not a valid fourpoint-coordinate comparison. No probe or learning code was changed.',
                limits_warning='Finite-L exact identification is stronger than required approximate/convergent identification. No all-probe or all-limit no-go is inferred.',
                rows=rows)
    (ROOT/'BLOCK_IDENTIFICATION_CHECKS.json').write_text(json.dumps(record,indent=2)+'\n')
    return record

if __name__=='__main__':
    r=fixture();print(json.dumps({'status':r['status'],'anti_derivative_range':[min(x['normalized_antiholomorphic_derivative'] for x in r['rows']),max(x['normalized_antiholomorphic_derivative'] for x in r['rows'])],
      'min_SU2_discriminant_difference':min(x['SU2_relative_discriminant_difference'] for x in r['rows']),
      'min_SU3_discriminant_difference':min(x['SU3_relative_discriminant_difference'] for x in r['rows'])},indent=2))
