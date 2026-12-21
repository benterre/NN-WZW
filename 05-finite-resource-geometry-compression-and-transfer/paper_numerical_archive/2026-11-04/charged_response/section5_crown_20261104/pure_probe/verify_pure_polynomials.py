"""Independent complex mode tests of the fixed pure charged probe construction."""
import json,numpy as np
from pure_radial_probe import PureProbe,ROOT,systems,RadialBank

def evaluate(poly,prefix,gamma):
    values=np.array([gamma[i,j] for i,j in poly['variables']])
    return np.sum(poly[prefix+'_coefficients']*np.prod(values[None,:]**poly[prefix+'_exponents'],axis=1))

def run():
    poly=np.load(ROOT/'PURE_MODE_POLYNOMIALS.npz');checks=[];independence=[]
    a,b,p=systems();P0=.2**(1/6)*.8**(1/3)*p
    for side,pairing in [('su2_3',P0),('su3_2',P0.T)]:
        q=PureProbe(side);v,_=q.public_sensor('source');w,_=q.public_sensor('target',pairing)
        B,K=q.source_basis(v);Q,T=q.target_basis(w,pairing)
        sb=np.linalg.svd(q.kets@B,compute_uv=False);st=np.linalg.svd(q.bras@T,compute_uv=False)
        assert min(sb[-1],st[-1])>1e-4
        independence.append(dict(side=side,source_coherent_bra_singular_values=sb.tolist(),target_coherent_ket_singular_values=st.tolist(),fixed_ket_norm=float(np.linalg.norm(q.kets@K)),fixed_bra_norm=float(np.linalg.norm(q.bras@Q))))
        for trial in range(4):
            rng=np.random.default_rng(720900+trial);gamma=np.zeros((4,4),complex)
            for i,j in poly['variables']:gamma[i,j]=rng.normal()+1j*rng.normal()
            for kind,pair in [('ket',q.ketpair),('bra',q.brapair)]:
                G=pair.basis_gram(gamma,True)
                extracted=np.array([evaluate(poly,f'{side}_{kind}_b{k}',gamma) for k in range(8)])
                err=float(abs(extracted-np.diag(G)).max());off=float(abs(G-np.diag(np.diag(G))).max())
                scale=max(1.,float(abs(G).max()));assert max(err,off)<1e-11*scale
                checks.append(dict(side=side,kind=kind,trial=trial,complex_determinant_max_error=err,same_grade_other_channel_max=off,scale=scale))
    report=dict(status='PASS independent complex determinant and pure-state-rank verification',
                checks=checks,preparation_independence=independence,
                determinant_test='direct compound determinants over actual Fock state arrays versus symbolic scalar polynomials; arbitrary complex equal-parity mode matrices',
                no_empirical_positive_Gram=True,no_invariant_pair_sum_for_preparation=True)
    (ROOT/'PURE_POLYNOMIAL_VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':run()
