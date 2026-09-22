"""Gaussian-limit raw-noise and alpha-two repeated-feature joint-limit checks."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from hermitian import Law,HermitianEngine,CartanMoments
from coefficients import POSITIONS,even_partitions,falling
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run


def variance_coefficients(e,s2,s4,g):
    cache={}
    def pool(items,scalar):
        fields=tuple(sorted((kind,0,i,c) for i,c in items for kind in (('s',) if scalar else ('p','q'))))
        if fields not in cache:
            out=np.zeros(4,complex)
            for partition in even_partitions(len(fields)):
                value=1.+0j
                for block in partition:value*=e.block(tuple(fields[j] for j in block))[0]
                coeff=falling(len(fields),len(partition));out[:len(coeff)]+=value*coeff
            cache[fields]=out
        return cache[fields]
    def two(items):return s2*pool(items,True)+g*pool(items,False)
    def mul(a,b):return np.convolve(a,b)[:4]
    items=((0,False),(1,False),(0,True),(1,True))
    moment=s4*pool(items,True)+g*pool(items,False)
    for pair in [((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))]:
        a=tuple(items[i] for i in pair[0]);b=tuple(items[i] for i in pair[1])
        moment+=mul(two(a),two(b))-s4*mul(pool(a,True),pool(b,True))-g*mul(pool(a,False),pool(b,False))
    mean=two(items[:2]);return (moment-mul(mean,mean.conj())).real*abs(e.z[0]-e.z[1])**4


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    z,w=POSITIONS[0][:2];rows=[]
    with progress_run('WZW raw-noise regulator mechanisms','Separated-point Gaussian floors and positive repeated-feature scaling') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Regulator settings',total=6,unit='settings') as task:
            for eps in [.3,.2,.1,.05,.025,.0125]:
                law=Law(.1*eps,max(24.,eps**-2),eps)
                e=HermitianEngine(law,[0.],(z,w),[np.inf],20);record={'epsilon':eps,'law':law.__dict__}
                for name,s2,s4,ng in [('A',2.5,6.25,1),('B',10.5,41.895,9)]:
                    c=CartanMoments(e,s2,s4,ng);mu=c.two(((0,False),(1,False)))[0,0]*(z-w)**2
                    variance=(c.four(((0,False),(1,False),(0,True),(1,True)))[0,0]*abs(z-w)**4).real-abs(mu)**2
                    leading=abs(z-w)**4*(2*s2+4*ng)**2/eps**4
                    record[name]={'raw_gaussian_variance':variance,'leading_asymptotic':leading,'ratio':variance/leading}
                record['parent_over_direct_variance']=record['B']['raw_gaussian_variance']/record['A']['raw_gaussian_variance']
                # IR leading repeated-feature coefficient: F8~144 L2^3 int p^-9 dp.
                p0=law.ir;analytic=18*law.L(2.)**3*p0**-8
                fields=tuple((k,0,i,c) for i,c in [(0,False),(1,False),(0,True),(1,True)] for k in ['p','q'])
                e2=HermitianEngine(law,[2.],(z,w),[1.],20)
                eight=e2.block(fields)[0].real
                record['alpha2_eight_field_exact']=float(eight)
                record['alpha2_eight_field_exact_over_IR_leading']=float(eight/analytic)
                record['alpha2_eight_field_exact_times_eps20']=float(eight*eps**20)
                for name,s2,s4,g in [('A',2.5,6.25,1),('B',10.5,41.895,9)]:
                    vc=variance_coefficients(e2,s2,s4,g)
                    record[name]['alpha2_raw_variance_coefficients']=vc.tolist()
                    scaled=vc*eps**np.array([4,8,14,20])
                    predicted=abs(z-w)**4*np.array([(2*s2+4*g)**2,6*(64*g+4*g*(2*s2+4*g))*.1**-2,(6912/5)*g*.1**-5,3888*g*.1**-8])
                    record[name]['scaled_alpha2_coefficients_expected_exponents_4_8_14_20']=scaled.tolist()
                    record[name]['predicted_scaled_coefficient_limits']=predicted.tolist()
                    record[name]['scaled_coefficients_over_predicted_limits']=(scaled/predicted).tolist()
                record['alpha2_eight_field_IR_leading']=analytic
                record['alpha2_eight_field_leading_times_eps20']=analytic*eps**20
                rows.append(record);task.advance()
    (out/'results.json').write_text(json.dumps({'rows':rows,'predicted_B_over_A_limit':(57/9)**2,
        'alpha2_feature_IR_exponent':-8,'alpha2_joint_epsilon_exponent':-20,
        'relay_connected':connected,'relay_flush_ok':run.flush_ok},indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
