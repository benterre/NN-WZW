"""Positive real scalar-derivative sector: exact global optima and angular checks."""
import json,sys
from math import comb
from pathlib import Path
import numpy as np
from alpha_law import Law
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def main():
    here=Path(__file__).resolve().parent;out=here/'results/positive_sector';out.mkdir(exist_ok=False)
    law=Law();alpha=np.round(np.arange(-2,3.0001,.025),10);p,w=law.quadrature(28);theta=np.arange(512)*2*np.pi/512
    result={'observable':'Coincident d-th real directional derivative of the real scalar phi; distinct from complex chiral s jets','rows':[]};arrays={'alpha':alpha}
    with progress_run('WZW positive scalar sector','Independent angular checks of scalar and real-derivative cumulant optima') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Real derivative orders',total=3,unit='orders') as task:
            for d in [0,1,2]:
                c2=comb(2*d,d)/4**d;c4=comb(4*d,2*d)/4**(2*d)
                variances=[];cumulants=[];discrepancies=[]
                for a in alpha:
                    prob=w*np.exp(2*a*np.log(p/law.p0)-law.logL(a))
                    pref=2*np.exp(.5*law.logL(a)-a*np.log(p/law.p0))*(2*p)**d
                    variance=(prob@(pref**2))/2*np.mean(np.cos(theta)**(2*d))
                    fourth=(prob@(pref**4))*9/8*np.mean(np.cos(theta)**(4*d))
                    exact=2**(4*d)*law.p0**(4*d)*(18*c4*law.L(a)*law.L(2*d-a)-12*c2*c2*law.L(d)**2)
                    kappa=fourth-3*variance**2;variances.append(variance);cumulants.append(kappa)
                    discrepancies.append(abs(kappa-exact)/max(1,abs(exact)))
                assert max(discrepancies)<1e-11
                assert abs(alpha[np.argmin(cumulants)]-d)<1e-10
                assert np.ptp(variances)/np.mean(variances)<1e-12
                arrays[f'order_{d}_cumulant_coefficient']=cumulants
                result['rows'].append({'derivative_order':d,'proved_unique_global_optimum':d,'grid_optimum':float(alpha[np.argmin(cumulants)]),
                    'maximum_formula_relative_difference':max(discrepancies),'minimum_cumulant_coefficient':min(cumulants),'alpha_independent_variance':float(np.mean(variances))})
                task.advance()
    result['relay_flush_ok']=run.flush_ok
    np.savez_compressed(out/'arrays.npz',**arrays)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
