"""Independent angular integrations and focused convention checks, CPU only."""
from pathlib import Path
import argparse,hashlib,json,sys
from math import factorial
import numpy as np
from scipy.special import roots_legendre,jv
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run
from kernels import Law,kernel,direct_kernel
from freefields import physical_models,Wick
from covariance_matched_control import make_wrong
from diagrams import compile_diagrams,Program


def encode(value):
    v=complex(value);return [v.real,v.imag]


def angular_checks():
    law=Law(.001,80,.3);nodes,weights=roots_legendre(700)
    t=np.log(law.ir)+(nodes+1)*law.logratio/2;p=np.exp(t)
    weights=weights*law.logratio/2*np.exp(-law.epsilon*p)/law.L
    theta=np.arange(1024)*2*np.pi/1024;mom=p[:,None]*np.exp(1j*theta)
    avg=lambda x:weights@np.mean(x,axis=1)
    z,w=.43+.12j,.1-.07j;d,s=z-w,z+w;result={'law':vars(law),'harmonics':[]}
    for order in range(1,5):
        for harmonic in [1,2]:
            f=np.cos if order%2==0 else np.sin
            actual=avg(mom**order*f(2*harmonic*np.real(mom*d)))
            phase=(1j**order if order%2==0 else 1j**(order-1))*np.exp(-1j*order*np.angle(d))
            expected=phase*weights@(p**order*jv(order,2*harmonic*abs(d)*p))
            result['harmonics'].append({'order':order,'harmonic':harmonic,'absolute_difference':abs(actual-expected)})
    cpp=-2j*law.L*mom*np.cos(2*np.real(mom*s));cpq=-2*law.L*mom*np.sin(2*np.real(mom*d))
    diag=avg(cpp*cpp-cpq*cpq)
    expected=law.L/4*(kernel(2,2*abs(s),law.ir,law.uv,law.epsilon)[0]/s**2-kernel(2,2*abs(d),law.ir,law.uv,law.epsilon)[0]/d**2)
    result['cartan_diagonal']={'angular':encode(diag),'bessel':encode(expected),'difference':abs(diag-expected)}
    # Raw ghost one-point, variance v_g=1.7, width one. Gaussian Wick at fixed W.
    vg=1.7
    raw=avg((2*vg*mom*np.cos(4*np.real(mom*z)))**2)
    i2=2*kernel(2,4*abs(z),law.ir,law.uv,law.epsilon)[0]
    corrected=-np.pi*vg**2/(16*law.Z*z*z)*i2
    notes=-np.pi*vg**2/(32*law.Z*z*z)*i2
    result['raw_ghost_onepoint']={'angular':encode(raw),'derived':encode(corrected),'literal_notes':encode(notes),'difference':abs(raw-corrected)}
    # Shared frequency pools: connected ss-beta-gamma, times width.
    a=.51+.09j;b=.23-.13j
    bf=-2*law.L*mom**2*np.cos(2*np.real(mom*a))
    gf=-2*law.L*mom*np.sin(2*np.real(mom*b))
    actual=avg(bf*gf)-avg(bf)*avg(gf)
    mixed=-2*law.L*sum(kernel(3,abs(v),law.ir,law.uv,law.epsilon)[0]/v**3 for v in [b+a,b-a])
    mixed+=kernel(2,abs(a),law.ir,law.uv,law.epsilon)[0]/a**2*kernel(1,abs(b),law.ir,law.uv,law.epsilon)[0]/b
    result['shared_pool_connected_times_width']={'angular':encode(actual),'derived':encode(mixed),'independent':encode(0),'difference':abs(actual-mixed)}
    # Repeated boson and ghost terms in the stress tensor.
    boson=avg(.25*48*law.L**2*mom**4*(.25+.125*np.cos(4*np.real(mom*d))))
    boson_ref=9*law.L/32*kernel(4,2*abs(d),law.ir,law.uv,law.epsilon)[0]/d**4
    ghost=avg(4*law.L**2*mom**4*(np.cos(2*np.real(mom*s))**2+np.cos(2*np.real(mom*d))**2))
    ghost_ref=3*law.L/8*sum(kernel(4,2*abs(v),law.ir,law.uv,law.epsilon)[0]/v**4 for v in [s,d])
    result['stress_repeated_terms']={'boson_angular':encode(boson),'boson_derived':encode(boson_ref),'boson_difference':abs(boson-boson_ref),
                                     'ghost_angular':encode(ghost),'ghost_derived':encode(ghost_ref),'ghost_difference':abs(ghost-ghost_ref)}
    return result


def wrong_control(task):
    base=physical_models()['B'];wrong=make_wrong(base,.1);z=[1.31+.17j,.62-.09j,.14+.03j]
    result={'angle':.1,'positions':[encode(v) for v in z],'rows':[]}
    for pattern in [(a,b) for a in range(3) for b in range(3)]+[(0,1,2),(1,0,2)]:
        entries={}
        for label,model in [('correct',base),('wrong',wrong)]:
            diagrams,_=compile_diagrams([model['currents'][a] for a in pattern])
            program=Program(diagrams,z[:len(pattern)],model['fields'])
            scale=(z[0]-z[1])**2 if len(pattern)==2 else (z[0]-z[1])*(z[1]-z[2])*(z[2]-z[0])
            finite=np.asarray([kernel(int(n),float(r),1e-5,1600000.,.000125)[0] for n,r in zip(program.orders,program.radii)])
            entries[label]={'continuum':encode(scale*program.evaluate()),'finite_annulus':encode(scale*program.evaluate(edge_factors=finite))}
        result['rows'].append({'pattern':pattern,**entries});task.advance()
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    result={'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with progress_run('Finite annulus: independent derivations','CPU angular quadrature, shared-pool moments and the retained wrong-current control') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Angular and repeated-feature identities',total=1,unit='derivations') as task:
            result['angular']=angular_checks();task.advance()
        with run.task('Covariance-matched wrong-current control',total=11,unit='components') as task:
            result['wrong_current']=wrong_control(task)
    result['relay_flush_ok']=run.flush_ok;(out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
