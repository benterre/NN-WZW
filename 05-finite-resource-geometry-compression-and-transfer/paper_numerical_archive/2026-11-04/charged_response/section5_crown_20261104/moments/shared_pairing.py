"""True shared-bank degree-12 pairing and frequency-sampling covariance.
No preparation fitting, no Wick-of-mean substitution, no change to field law.
"""
from pathlib import Path
import sys, json, hashlib, time
import numpy as np
from scipy.special import jv
from multiset_moments import EmpiricalMoments, matrix_polynomials, multiply, add_scaled, VARIABLES

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT.parent/'section5_finite_neural_20261104'
OUT = ROOT/'moments'
WIDTHS = [4, 16, 64, 256, 32768, 131072, 524288, 2097152]


def run():
    start = time.perf_counter()
    data = np.load(PREVIOUS/'ensemble_mode/MODE_POLYNOMIALS.npz')
    reference = np.load(PREVIOUS/'identification/highwidth_frozen/REFERENCE.npz')
    saved_means = np.load(PREVIOUS/'ensemble_mode/FINITE_L_MODE_EXPECTATIONS.npz')
    protocol = {'status':'Frozen before degree12 results; prior degree6 outcomes known',
                'widths':WIDTHS, 'epsilon':.02,'lower':.001,'upper':400.,'R':1.,'S':.5,
                'grade':2,'quadrature_orders':[20,32],
                'object':'E[f A_L^T P B_L] with a SHARED frequency bank, not product of means',
                'covariance':'E[z z^dagger]-E[z]E[z]^dagger for eight source/target response entries at x0',
                'source_files':{str(p.relative_to(PREVIOUS)):hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [PREVIOUS/'ensemble_mode/MODE_POLYNOMIALS.npz',PREVIOUS/'identification/highwidth_frozen/REFERENCE.npz']}}
    path = OUT/'SHARED_PAIRING_PROTOCOL.json'
    assert not path.exists(), 'Preserve completed run'
    path.write_text(json.dumps(protocol,indent=2)+'\n')
    coarse, fine = EmpiricalMoments(order=20), EmpiricalMoments(order=32)
    rows=[]; arrays={}; max_mean=max_refinement=0.
    for width in WIDTHS:
        paired=[]; product_of_means=[]; covariances=[]; means=[]
        for x in reference['x']:
            aa=matrix_polynomials(data,'su2_3',x,reference['source_normalizer'])
            bb=matrix_polynomials(data,'su3_2',x,reference['target_normalizer'])
            am=np.asarray([[fine.expected(v,width) for v in row] for row in aa])
            bm=np.asarray([[fine.expected(v,width) for v in row] for row in bb])
            node=np.where(reference['x']==x)[0][0]
            max_mean=max(max_mean,float(abs(am-saved_means[f'L{width}_su2_3_response'][node]).max()),
                         float(abs(bm-saved_means[f'L{width}_su3_2_response'][node]).max()))
            joint=np.zeros((2,2),complex)
            for a in range(2):
                for b in range(2):
                    polynomial={}
                    for i in range(2):
                        for j in range(2):
                            add_scaled(polynomial,multiply(aa[i][a],bb[j][b]),reference['P'][i,j])
                    joint[a,b]=fine.expected(polynomial,width)
                    other=coarse.expected(polynomial,width)
                    max_refinement=max(max_refinement,float(abs(joint[a,b]-other))/max(1.,float(abs(joint[a,b]))))
            factor=x**(1/6)*(1-x)**(1/3)
            paired.append(factor*joint)
            product_of_means.append(factor*am.T@reference['P']@bm)
            if x==.2:
                polynomials=[v for row in aa+bb for v in row]
                mu=np.r_[am.ravel(),bm.ravel()]
                covariance=np.array([[fine.expected(multiply(u,v,True),width) for v in polynomials] for u in polynomials])-np.outer(mu,mu.conjugate())
                assert abs(covariance-covariance.conj().T).max()<1e-7*max(1.,float(abs(covariance).max()))
                eigenvalues=np.linalg.eigvalsh((covariance+covariance.conj().T)/2)
                assert eigenvalues.min()>-1e-7*max(1.,float(abs(covariance).max()))
                arrays[f'L{width}_x0_covariance']=covariance
                arrays[f'L{width}_x0_mean']=mu
                relative_sd=float(np.sqrt(max(0.,np.trace(covariance).real))/np.linalg.norm(mu))
        paired=np.asarray(paired); product_of_means=np.asarray(product_of_means)
        def rrms(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(np.broadcast_to(b,a.shape)))
        rows.append({'L':width,'expected_shared_pairing_to_P0_RRMS':rrms(paired,reference['P0']),
                     'product_of_means_pairing_to_P0_RRMS':rrms(product_of_means,reference['P0']),
                     'collision_covariance_pairing_correction_RRMS':rrms(paired,product_of_means),
                     'single_bank_joint_response_relative_RMS_fluctuation_at_x0':relative_sd})
        arrays[f'L{width}_expected_shared_pairing']=paired
        arrays[f'L{width}_product_of_mean_pairing']=product_of_means
    assert max_mean<1e-9
    assert max_refinement<1e-9
    np.savez(OUT/'SHARED_PAIRING.npz',x=reference['x'],P=reference['P'],P0=reference['P0'],**arrays)
    report={'status':'PASS full degree12 sharedfrequency expectation and covariance computed',
            'protocol':protocol,'max_degree6_mean_replay_absolute':max_mean,
            'max_degree12_radial_refinement_relative_scaled':max_refinement,
            'rows':rows,'elapsed_seconds':time.perf_counter()-start,
            'scope':'Numerical quadrature with exact collision combinatorics, not symbolic arithmetic; covariance is over positive frequency law after conditional Berezin integration'}
    (OUT/'SHARED_PAIRING.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':run()
