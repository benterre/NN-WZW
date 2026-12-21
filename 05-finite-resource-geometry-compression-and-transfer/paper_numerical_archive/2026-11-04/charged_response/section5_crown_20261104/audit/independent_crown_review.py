"""Independent replay of crown moments and no-refit evaluation; no mutations."""
from pathlib import Path
from itertools import product
from math import factorial,prod
from functools import lru_cache
import sys,json,hashlib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'audit';OLD=ROOT.parent/'section5_finite_neural_20261104'
sys.path.insert(0,str(ROOT/'moments'))
from multiset_moments import EmpiricalMoments

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rrms(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))
def feature(s):
    p=s[:,None]*np.array([.7,1.4,2.1]);return np.column_stack([np.ones(len(s)),np.sin(p),np.cos(p)])
def predict(state,s):
    a=s[:,None]
    for i in (0,2):a=np.tanh(a@state[f'net.{i}.weight'].T+state[f'net.{i}.bias'])
    return a@state['net.4.weight'].T+state['net.4.bias']

def audit_learning():
    report=json.loads((ROOT/'learning/NO_REFIT_RESULTS.json').read_text());z=np.load(ROOT/'continuum/GRADE3_RESPONSES.npz')
    previous=json.loads((OLD/'ensemble_learning/RESULTS.json').read_text())
    cases=[k[:-len('_su2_3')] for k in z.files if k.endswith('_su2_3')]
    keep=np.array([i for i,x in enumerate(z['x']) if .105-1e-12<=x<=.395+1e-12 and not any(np.isclose(x,v) for v in [.1,.2,.25,.345,.4])]);xs=z['x'][keep]
    assert len(xs)==29 and len(cases)==20
    indexed={(r['direction'],r['family'],r['case']):r for r in report['rows']}
    assert len(indexed)==200
    errors=[];states=[];primary=[];cached=0.;counts=[]
    for fam in previous['results']:
        direction=fam['direction'];family=fam['family'];folder=OLD/'ensemble_learning'/direction/f'family{family}'
        d=np.load(folder/'source_data.npz');s=d['s_test'];truth=feature(s)@d['hidden_preparation_coefficients']
        state={k:v.numpy() for k,v in torch.load(folder/'source_model.pt',map_location='cpu',weights_only=True).items()}
        estimate=predict(state,s);err=float(abs(estimate-d['source_prediction']).max());assert err<2e-12;states.append(err)
        inverse=np.linalg.inv(d['P0']);other='su3_2' if direction=='A_to_B' else 'su2_3'
        target=feature(s)@d['source_LS_coefficients'];kzop=z[f'{other}_KZ'][keep]@inverse
        kz=np.einsum('xij,sj->sxi',kzop,truth)
        assert len(s)==201 and all(not np.isclose(xs[:,None],np.array([.1,.2,.25,.345,.4])[None,:]).any() for _ in [0])
        counts.append({'direction':direction,'family':family,'source_fit_scalars':d['source_values'].size,'source_validation_scalars':d['source_validation_values'].size,'Cartesian_vectors':len(s)*len(xs)})
        for case in cases:
            h=z[f'{case}_{other}'][keep]@inverse;native=np.einsum('xij,sj->sxi',h,truth);pred=np.einsum('xij,sj->sxi',h,estimate)
            ls=np.einsum('xij,sj->sxi',h,target);baseline=np.einsum('xij,sj->sxi',h,d['target_prediction'])
            wrong=np.einsum('xij,sj->sxi',h@np.diag([1.,-1.]),estimate)
            rel=np.linalg.norm(pred-native,axis=-1)/np.maximum(np.linalg.norm(native,axis=-1),1e-30)
            row={'native_RRMS':rrms(pred,native),'prediction_KZ_RRMS':rrms(pred,kz),'physical_native_KZ_RRMS':rrms(native,kz),
                 'exact_source_LS_native_RRMS':rrms(ls,native),'frozen_previous_targettrained_native_RRMS':rrms(baseline,native),
                 'wrong_pairing_native_RRMS':rrms(wrong,native),'estimation_error_on_KZ_scale':float(np.linalg.norm(pred-native)/np.linalg.norm(kz)),
                 'max_single_vector_native_relative':float(rel.max()),'native_vectors_over_1percent':int((rel>.01).sum())}
            row['triangle_error_budget_on_KZ_scale']=row['estimation_error_on_KZ_scale']+row['physical_native_KZ_RRMS']
            for k,v in row.items():errors.append(abs(v-indexed[direction,family,case][k]))
            if case==report['protocol']['primary_target']:
                primary.append({'direction':direction,'family':family,**row})
                saved=np.load(ROOT/f'learning/PRIMARY_{direction}_family{family}.npz')
                for key,val in [('x',xs),('s',s),('native_target',native),('prediction',pred),('KZ_target',kz),('exact_source_prediction',ls)]:
                    cached=max(cached,float(abs(saved[key]-val).max()))
    assert max(errors)<1e-11 and cached<1e-11
    assert all(p['native_RRMS']<.01 and p['prediction_KZ_RRMS']<.01 for p in primary)
    dependency={p:sha(ROOT/p)==h for p,h in report['protocol']['dependencies'].items()};assert all(dependency.values())
    return {'status':'PASS independent NumPy forward and all 200 metric-cell replay','source_models':len(states),'max_weight_forward_error':max(states),
            'max_metric_absolute_error':max(errors),'max_saved_primary_array_error':cached,'source_counts':counts,'dependency_hash_matches':dependency,
            'all_ten_primary_native_RRMS_under_1percent':True,'all_ten_primary_full_KZ_RRMS_under_1percent':True,
            'primary_max_single_vector_relative':max(p['max_single_vector_native_relative'] for p in primary),
            'uniform_pointwise_under_1percent':False,'primary':primary,
            'scientific_scope':['No new optimization: frozen old grade2 source learners are evaluated on new grade3 native target basis.',
                                'Hidden preparation coefficients enter truth and diagnostics only; forward(state,s) receives controls and frozen weights.',
                                'Known target physical basis calculations remain a separate supplied cost; zero unknown target-preparation labels is correct.',
                                'Exact noiseless source Fourier LS succeeds at machine precision; this is no demonstrated neural or total-cost advantage.',
                                'Frozen old target-trained baseline is an out-of-grade comparator, not a newly target-trained grade3 optimum.',
                                'Family-level RRMS<1percent is not a uniform pointwise vector claim; all 200 regime cells and larger local errors are retained.']}

def conje(e):return (e[0],e[5],e[2],e[6],e[4],e[1],e[3])
def polyprod(a,b,conjugate=False):
    c={}
    for e,u in a.items():
        for f,v in b.items():
            if conjugate:f,v=conje(f),np.conj(v)
            key=tuple(x+y for x,y in zip(e,f));c[key]=c.get(key,0)+u*v
    return c

def audit_moments():
    moment=EmpiricalMoments(order=17);fine=EmpiricalMoments(order=32)
    @lru_cache(None)
    def independent(counts,width):
        """Coefficient of (E exp(sum t_i g_i))^L by binary polynomial power.

        Independent of the distinguished-slot recursion and of the delivered
        binomial-sum EGF verifier. Polynomial products are clipped to counts.
        """
        counts=tuple(int(v) for v in counts);r=sum(counts);zero=(0,)*7
        if not r:return 1.
        base={e:moment.one_feature(e)/prod(factorial(n) for n in e)
              for e in product(*(range(n+1) for n in counts))}
        base[zero]=1.  # Empty moment is exactly one, not a quadrature mass power.
        base={e:v for e,v in base.items() if v};out={zero:1.};power=base;L=int(width)
        def mul(a,b):
            q={}
            for e,u in a.items():
                for f,v in b.items():
                    c=tuple(x+y for x,y in zip(e,f))
                    if all(x<=y for x,y in zip(c,counts)):q[c]=q.get(c,0.)+u*v
            return q
        while L:
            if L&1:out=mul(out,power)
            L//=2
            if L:power=mul(power,power)
        return out.get(counts,0.)*prod(factorial(n) for n in counts)/width**r
    data=np.load(OLD/'ensemble_mode/MODE_POLYNOMIALS.npz');ref=np.load(OLD/'identification/highwidth_frozen/REFERENCE.npz');saved=np.load(ROOT/'moments/SHARED_PAIRING.npz')
    singles=set(tuple(e)+(0,0) for k in data.files if k.endswith('_exponents') for e in data[k]);exps=set()
    for e in singles:
        for f in singles:
            exps.add(tuple(x+y for x,y in zip(e,f)));exps.add(tuple(x+y for x,y in zip(e,conje(f))))
    widths=[4,16,64,256,32768,131072,524288,2097152];maxrec=0.
    for L in widths:
        for e in exps:
            a=independent(e,L);b=fine.empirical(e,L);maxrec=max(maxrec,abs(a-b)/max(1.,abs(b)))
    assert maxrec<1e-10
    def expectation(p,L):return sum(c*independent(e,L) for e,c in p.items())
    def matpoly(side,x,norm):
        p=[[{} for _ in range(2)] for _ in range(2)]
        for ch in range(2):
            a=float(data[f'{side}_c{ch}_alpha'])
            for n in range(3):
                for e,w in zip(data[f'{side}_c{ch}_n{n}_exponents'],data[f'{side}_c{ch}_n{n}_coefficients']):
                    e=tuple(e)+(0,0)
                    for i in range(2):
                        for j in range(2):p[i][j][e]=p[i][j].get(e,0)+x**(a+n)*w[i]*norm[ch,j]
        return p
    maxpair=maxcov=maxmean=0.;rows=[]
    for L in widths:
        pair=[];meanspair=[];mincov=None
        for x in ref['x']:
            aa=matpoly('su2_3',x,ref['source_normalizer']);bb=matpoly('su3_2',x,ref['target_normalizer'])
            am=np.array([[expectation(p,L) for p in row] for row in aa]);bm=np.array([[expectation(p,L) for p in row] for row in bb])
            joint=np.zeros((2,2),complex)
            for a in range(2):
                for b in range(2):
                    for i in range(2):
                        for j in range(2):joint[a,b]+=ref['P'][i,j]*expectation(polyprod(aa[i][a],bb[j][b]),L)
            factor=x**(1/6)*(1-x)**(1/3);pair.append(factor*joint);meanspair.append(factor*am.T@ref['P']@bm)
            if x==.2:
                pp=[p for row in aa+bb for p in row];mu=np.r_[am.ravel(),bm.ravel()]
                cov=np.array([[expectation(polyprod(p,q,True),L) for q in pp] for p in pp])-np.outer(mu,mu.conj())
                prior=saved[f'L{L}_x0_covariance'];maxcov=max(maxcov,float(abs(cov-prior).max()/max(1.,abs(prior).max())))
                maxmean=max(maxmean,float(abs(mu-saved[f'L{L}_x0_mean']).max()/max(1.,abs(mu).max())))
                mincov=float(np.linalg.eigvalsh((cov+cov.conj().T)/2).min())
                fluct=float(np.sqrt(max(0,np.trace(cov).real))/np.linalg.norm(mu))
        pair=np.array(pair);meanspair=np.array(meanspair);prior=saved[f'L{L}_expected_shared_pairing']
        maxpair=max(maxpair,float(abs(pair-prior).max()/max(1.,abs(prior).max())))
        rows.append({'L':L,'shared_pairing_P0_RRMS':rrms(pair,np.broadcast_to(ref['P0'],pair.shape)),
                     'product_of_means_P0_RRMS':rrms(meanspair,np.broadcast_to(ref['P0'],pair.shape)),
                     'single_bank_relative_RMS_at_x0':fluct,'covariance_min_eigenvalue':mincov})
    assert maxpair<1e-9 and maxcov<1e-9 and maxmean<1e-9
    mc=json.loads((ROOT/'moments/MOMENT_VERIFICATION.json').read_text())
    assert (ROOT/'moments/SUPERSEDED_MC_MISSING_RADIAL_FACTOR.json').exists()
    return {'status':'PASS independent clipped-EGF power, 17point quadrature and all shared-pairing/covariance replay',
            'exponents':len(exps),'widths':widths,'max_moment_relative_scaled_error_vs_recursion32':maxrec,
            'max_shared_pairing_relative_scaled_replay':maxpair,'max_covariance_relative_scaled_replay':maxcov,'max_mean_relative_scaled_replay':maxmean,
            'Monte_Carlo_verifier_review':'Corrected S^(1-k) factor matches actual neural mode formula; only independent MC verifier was corrected, production moments already had factor. Superseded diagnostic is preserved.',
            'MC_max_absolute_real_zscore':max(abs(r['real_difference_in_standard_errors']) for r in mc['records']),
            'scope':'Two-stage shared-frequency expectation and positive frequency-law covariance after Berezin contraction; not a positive Berezin measure or learned-noise experiment.',
            'rows':rows}

def main():
    report={'status':'PASS scoped independent scientific review','learning':audit_learning(),'moments':audit_moments(),
            'pointwise_holomorphy_obstruction':{'status':'PASS as scoped','reason':'Compact support and fixed-coefficient finite point-polynomials/derivatives yield bounded real-analytic amplitudes on R2; CR identity extends globally and Liouville forces constant. Invertible R0 excludes nonzero constant homogeneous KZ solutions.',
                'essential_scope':'Excludes coordinate singular factors, angular/contour readouts, regulator limits and general nonholomorphic spectators. It does not prove a universal projective scalar no-go.'},
            'grade_realization':'Actual D3 and D4 physical CAR Fock/Gram/null/Riesz inputs verified separately; read GRADE3_PHYSICAL_RESULTS.json, GRADE4_PHYSICAL_RESULTS.json and PHYSICAL_GRADE_CONVERGENCE.json.'}
    paths=['theory/POINTWISE_HOLOMORPHY_OBSTRUCTION.tex','moments/multiset_moments.py','moments/shared_pairing.py','moments/MOMENT_VERIFICATION.json','learning/no_refit_grade3.py','learning/NO_REFIT_RESULTS.json']
    report['reviewed_sha256']={p:sha(ROOT/p) for p in paths}
    (OUT/'INDEPENDENT_CROWN_REVIEW.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['learning','moments']},indent=2))
    print(json.dumps({'learning_max_metric_error':report['learning']['max_metric_absolute_error'],'moments_max_relative_error':report['moments']['max_moment_relative_scaled_error_vs_recursion32']}))
if __name__=='__main__':main()
