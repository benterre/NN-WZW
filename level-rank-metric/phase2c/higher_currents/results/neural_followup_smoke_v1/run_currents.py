"""CPU CAR moment and Born-measurement experiments; one relay at command entry."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from scipy.special import comb
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "level-rank-metric/phase2b/source"))
from direct_wzw_progress import progress_run
from nnwzw.blocks.subspace import FeatureNetwork


def pauli():
    return np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], complex) / 2


def contraction_matrix(points, cutoff=None):
    """Ordered radial fermion contractions, with signed backwards entries."""
    z = np.asarray(points, float)
    if not np.all(np.diff(z) < 0) or np.any(z <= 0):
        raise ValueError("positive decreasing radial positions required")
    d = np.zeros((len(z), len(z)))
    for i in range(len(z)):
        for j in range(i + 1, len(z)):
            factor = 1. if cutoff is None else 1 - (z[j] / z[i]) ** cutoff
            d[i, j] = factor / (z[i] - z[j])
            d[j, i] = -d[i, j]
    return d


def current_cumulant(generators, points, cutoff=None, channels=1):
    """Connected ordered current cumulant by fermion loops, normalized by sqrt K."""
    n = len(generators)
    if n < 2:
        raise ValueError("centered insertions of order at least two required")
    d = contraction_matrix(points, cutoff)
    answer = 0j
    for perm in itertools.permutations(range(1, n)):
        cycle = (0,) + perm
        spatial = np.prod([d[cycle[i], cycle[(i+1) % n]] for i in range(n)])
        product = generators[0].copy()
        for index in reversed(perm):
            product = product @ generators[index]
        answer += spatial * np.trace(product)
    return (-1)**(n-1) * channels**(1-n/2) * answer


def second_quantization(b):
    """Independent occupation-basis CAR implementation, for small checks only."""
    n = len(b)
    rows, cols, values = [], [], []
    for state in range(1 << n):
        for j in range(n):
            if not (state >> j) & 1:
                continue
            removed = state ^ (1 << j)
            sign1 = (-1)**((state & ((1 << j)-1)).bit_count())
            for i in range(n):
                if (removed >> i) & 1 or b[i, j] == 0:
                    continue
                sign2 = (-1)**((removed & ((1 << i)-1)).bit_count())
                rows.append(removed | (1 << i)); cols.append(state)
                values.append(sign1 * sign2 * b[i, j])
    return csr_matrix((values, (rows, cols)), shape=(1 << n, 1 << n))


def fock_current(generator, z, cutoff):
    q = np.arange(-cutoff, cutoff)
    b = np.kron(generator, np.outer(z**q.astype(float), z**(-q.astype(float)-1)))
    return second_quantization(b)


def ordered_moment(ops, state):
    v = state
    for op in reversed(ops):
        v = op @ v
    return np.vdot(state, v)


def small_fock_checks():
    t = pauli(); h = 2; z = [1.6, 1.3, 1.05, .85]
    occupied = sum(1 << (color*2*h + mode) for color in range(2) for mode in range(h))
    state = np.zeros(1 << (4*h), complex); state[occupied] = 1
    checks = []
    for labels in [[0,0], [0,1,2], [0,1,0,1], [2,2,2,2]]:
        ops = [fock_current(t[a], x, h) for a, x in zip(labels,z)]
        actual = ordered_moment(ops,state)
        if len(ops) == 4:
            actual -= sum(ordered_moment([ops[a],ops[b]],state) *
                          ordered_moment([ops[c],ops[d]],state)
                          for a,b,c,d in [(0,1,2,3),(0,2,1,3),(0,3,1,2)])
        loop = current_cumulant([t[a] for a in labels],z[:len(labels)],h)
        checks.append(dict(labels=labels, fock=[float(actual.real),float(actual.imag)],
                           loop=[float(loop.real),float(loop.imag)],error=float(abs(actual-loop))))
    # Same-site Hermitian spin product: imaginary ordered moment cannot be
    # reproduced by products of jointly real measurement values.
    p = .375
    local_ops = [second_quantization(a).toarray() for a in t]
    rho = np.diag([(1-p)**2,p*(1-p),p*(1-p),p*p])
    product = local_ops[0] @ local_ops[1] @ local_ops[2]
    herm = (product+product.conj().T)/2
    anti = (product-product.conj().T)/(2j)
    eigenvalues, eigenvectors = np.linalg.eigh(anti)
    probabilities = np.diag(eigenvectors.conj().T @ rho @ eigenvectors).real
    measured = np.random.default_rng(2026091591).choice(eigenvalues, size=262144, p=probabilities)
    return dict(checks=checks, maximum_error=max(r['error'] for r in checks),
                same_site_ordered_xyz_imag=float(np.trace(rho @ product).imag),
                same_site_expected_imag=p*(1-p)/4,
                real_part_norm=float(np.linalg.norm(herm)),
                antihermitian_measurement_values=eigenvalues.tolist(),
                antihermitian_measurement_probabilities=probabilities.tolist(),
                independent_product_measurements=len(measured),
                measured_xyz_imag=float(measured.mean()),
                measured_xyz_standard_error=float(measured.std(ddof=1)/math.sqrt(len(measured))))


def chiral_checks(protocol):
    t = pauli(); z = protocol['radial_points']; records=[]
    # [a,b,c,d]=[x,y,x,y]: f^{xy z}f^{xy z}=1, second f product=0.
    a = contraction_matrix(z)
    f3 = a[0,1]*a[1,2]*a[2,0]
    cycle4 = a[0,1]*a[1,2]*a[2,3]*a[3,0]
    expected = [.5*a[0,1]**2, -.5j*f3, .5*cycle4]
    labels = [[0,0],[0,1,2],[0,1,0,1]]
    for h in protocol['cutoffs']:
        for n, lab, ref in zip([2,3,4],labels,expected):
            value = current_cumulant([t[i] for i in lab],z[:n],h)
            records.append(dict(cutoff=h,order=n, real=float(value.real),imag=float(value.imag),
                                exact_real=float(np.real(ref)),exact_imag=float(np.imag(ref)),
                                relative_error=float(abs(value-ref)/abs(ref))))
    return dict(records=records, fock=small_fock_checks())


def charge_law(k,p):
    """Born law of difference of two independent Binomial(K,p) occupations."""
    n=np.arange(k+1)
    weights=comb(k,n)*p**n*(1-p)**(k-n)
    values=np.arange(-k,k+1)/math.sqrt(2*k*p*(1-p))
    probabilities=np.convolve(weights,weights[::-1])
    return values,probabilities


def noisy_moments(values,probabilities,sd,order=8):
    # Unit total variance; all fixed laws have raw variance one before noise.
    moments=[]
    for n in range(order+1):
        value=0.
        for j in range(0,n+1,2):
            gaussian=math.factorial(j)/(2**(j//2)*math.factorial(j//2))*sd**j
            value+=math.comb(n,j)*gaussian*np.sum(probabilities*values**(n-j))
        moments.append(float(value/(1+sd*sd)**(n/2)))
    return np.array(moments)


def population_mmd(law0,law1,sd,bandwidth):
    # Gaussian kernel after independent Gaussian detector noise and rescaling.
    scale=math.sqrt(1+sd*sd); noise=sd/scale
    def expectation(left,right):
        x,p=left;y,q=right
        length=bandwidth**2+2*noise**2
        gram=bandwidth/math.sqrt(length)*np.exp(-((x[:,None]-y[None,:])/scale)**2/(2*length))
        return float(p @ gram @ q)
    return expectation(law0,law0)+expectation(law1,law1)-2*expectation(law0,law1)


def sample_law(rng,law,n,sd):
    x,p=law
    return (rng.choice(x,size=n,p=p)+rng.normal(0,sd,n))/math.sqrt(1+sd*sd)


def fourth_feature(x):
    return x**4-6*x*x+3


def mmd_permutation(x,y,bandwidth,permutations,rng):
    # Paired signs with exactly balanced class counts; unbiased two-sample MMD.
    n=len(x);all_values=np.concatenate([x,y])
    gram=np.exp(-(all_values[:,None]-all_values[None,:])**2/(2*bandwidth**2))
    np.fill_diagonal(gram,0)
    ones=np.ones(2*n)
    total=float(ones@gram@ones)
    def statistic(sign):
        within=(total+float(sign@gram@sign))/2
        between=(total-float(sign@gram@sign))/2
        return within/(n*(n-1))-between/n**2
    sign=np.r_[np.ones(n),-np.ones(n)];observed=statistic(sign)
    exceed=0
    for _ in range(permutations):
        exceed+=statistic(rng.permutation(sign))>=observed
    return dict(unbiased_mmd2=observed,permutation_p=(1+exceed)/(1+permutations),
                permutations=permutations,sample_per_class=n)


def fixed_measurements(protocol,progress,smoke=False):
    p=protocol['occupied_rank']/protocol['measurement_L'];sd=protocol['noise_sd']
    laws=[charge_law(k,p) for k in [2,3]]
    moments=[noisy_moments(*law,sd) for law in laws]
    mu=np.array([m[4]-6*m[2]+3 for m in moments])
    variances=np.array([m[8]-12*m[6]+42*m[4]-36*m[2]+9-u*u for m,u in zip(moments,mu)])
    delta=mu[1]-mu[0]; variance=np.mean(variances)+delta*delta/4
    slope=delta/(2*variance);intercept=-slope*np.mean(mu)
    repeats=2 if smoke else protocol['learning_repeats']
    ntrain=1000 if smoke else protocol['train_per_class']
    ntest=5000 if smoke else protocol['test_per_class']
    results=[]
    with progress.task('Independent charge-law learning repeats',total=repeats,unit='fits') as task:
        for repeat in range(repeats):
            rng=np.random.default_rng(protocol['fixed_law_seed']+repeat)
            x=np.concatenate([sample_law(rng,law,ntrain,sd) for law in laws]);y=np.repeat([-1.,1.],ntrain)
            feature=fourth_feature(x);design=np.column_stack([np.ones(len(x)),feature])
            coeff=np.linalg.lstsq(design,y,rcond=None)[0]
            testx=np.concatenate([sample_law(rng,law,ntest,sd) for law in laws]);testy=np.repeat([-1.,1.],ntest)
            testfeature=fourth_feature(testx)
            gain=1-(coeff[0]+coeff[1]*testfeature-testy)**2
            oracle_gain=1-(intercept+slope*testfeature-testy)**2
            results.append(dict(repeat=repeat,coefficients=coeff.tolist(),risk_reduction=float(gain.mean()),
                                test_standard_error=float(gain.std(ddof=1)/math.sqrt(len(gain))),
                                population_coefficients_test_gain=float(oracle_gain.mean())))
            task.advance()
    rng=np.random.default_rng(protocol['fixed_law_seed']+10000)
    ns=200 if smoke else protocol['mmd_sample_per_class']
    perms=19 if smoke else protocol['mmd_permutations']
    with progress.task('Independent MMD permutation test',total=1,unit='tests') as task:
        sampled=mmd_permutation(*(sample_law(rng,law,ns,sd) for law in laws),protocol['mmd_bandwidth'],perms,rng)
        task.advance()
    return dict(p=p,detector_noise_sd=sd,mean_zero_unit_variance=True,
                normalized_fourth_cumulants=mu.tolist(),exact_population_risk_reduction=float(delta**2/(4*variance)),
                exact_mmd2=population_mmd(*laws,sd,protocol['mmd_bandwidth']),
                repeated_fits=results,mmd=sampled,
                laws=[dict(K=k,values=x.tolist(),probabilities=w.tolist()) for k,(x,w) in zip([2,3],laws)])


def dpp_two_site_probabilities(p,sites=(0,1)):
    a,b=sites
    joint=float((p[a,a]*p[b,b]-p[a,b]*p[b,a]).real)
    pa=float(p[a,a].real);pb=float(p[b,b].real)
    return np.array([1-pa-pb+joint,pa-joint,pb-joint,joint])


def mixed_charge_cumulants(p,weights):
    """Commuting diagonal charge cumulants via log determinant coefficients."""
    from itertools import combinations
    n=len(weights);indices=tuple(range(n));identity=np.eye(len(p))
    # Moment generating det(I-P+P exp(sum t_i W_i)); diagonal W_i commute.
    subset={}
    for size in range(1,n+1):
        for s in combinations(indices,size):
            subset[s]=p@np.diag(np.prod([weights[i] for i in s],axis=0))
    answer=0j
    def ordered_partitions(left,blocks):
        if blocks==1:
            yield [tuple(left)];return
        for size in range(1,len(left)-blocks+2):
            for first in combinations(left,size):
                rest=tuple(i for i in left if i not in first)
                for remaining in ordered_partitions(rest,blocks-1):
                    yield [first]+remaining
    for count in range(1,n+1):
        for partition in ordered_partitions(indices,count):
            product=identity
            for s in partition:product=product@subset[s]
            answer+=(-1)**(count+1)*np.trace(product)/count
    return float(np.real_if_close(answer).real)


def commuting_checks():
    l=8;m=3;fourier=np.exp(2j*np.pi*np.outer(np.arange(l),np.arange(l))/l)/math.sqrt(l)
    p=fourier[:,:m]@fourier[:,:m].conj().T
    basis=np.eye(l)
    probabilities=dpp_two_site_probabilities(p)
    records={}
    # Mixed n_x,n_x,n_y and n_x,n_x,n_y,n_y; direct finite four-outcome law.
    outcomes=np.array([[0,0],[1,0],[0,1],[1,1]],float)
    center=outcomes-probabilities@outcomes
    cxy=float(probabilities@(center[:,0]*center[:,1]))
    vx=float(probabilities@center[:,0]**2);vy=float(probabilities@center[:,1]**2)
    third=float(probabilities@(center[:,0]**2*center[:,1]))
    fourth=float(probabilities@(center[:,0]**2*center[:,1]**2))-vx*vy-2*cxy*cxy
    for label,weights,reference in [('xxy',[basis[0],basis[0],basis[1]],third),
                                    ('xxyy',[basis[0],basis[0],basis[1],basis[1]],fourth)]:
        value=mixed_charge_cumulants(p,weights)
        records[label]=dict(trace_formula=value,direct_probability=reference,error=abs(value-reference))
    # Full occupation-law positivity and normalization: projection DPP minors.
    mass=0.;minimum=1.;marginal=np.zeros(l)
    for subset in itertools.combinations(range(l),m):
        probability=float(np.linalg.det(p[np.ix_(subset,subset)]).real)
        mass+=probability;minimum=min(minimum,probability);marginal[list(subset)]+=probability
    return dict(probabilities=probabilities.tolist(),mixed_cumulants=records,
                full_dpp_probability_sum=mass,minimum_probability=minimum,
                marginal_error=float(np.max(np.abs(marginal-np.diag(p).real))))


def neural_measurements(protocol,progress,smoke=False):
    l=protocol['measurement_L'];m=protocol['occupied_rank']
    fourier=np.exp(2j*np.pi*np.outer(np.arange(l),np.arange(l))/l)/math.sqrt(l)
    draws=128 if smoke else protocol['neural_draws_per_width'];shots=protocol['shots_per_neural_draw']
    records=[];saved={}
    for width,seedbase in zip(protocol['hidden_widths'],protocol['neural_seed_bases']):
        pvalues=[];deviation=0.
        with progress.task(f'O9 width {width}: independent initializations',total=draws,unit='networks') as task:
            for draw in range(draws):
                p=FeatureNetwork(l,m,width,seedbase+draw).projector()
                deviation=max(deviation,float(np.linalg.norm(p@p-p)))
                measurement_p=fourier@p@fourier.conj().T
                pvalues.append(float(measurement_p[0,0].real))
                task.advance()
        pvalues=np.array(pvalues);s=pvalues*(1-pvalues);mean_s=float(s.mean())
        saved[f'width{width}_site_probabilities']=pvalues
        width_results=[]
        with progress.task(f'O9 width {width}: conditional Born draws',total=len(protocol['channel_counts']),unit='levels') as task:
            for k in protocol['channel_counts']:
                rng=np.random.default_rng(seedbase+1000000+k)
                counts=rng.binomial(k,pvalues[:,None],size=(draws,shots))-rng.binomial(k,pvalues[:,None],size=(draws,shots))
                values=counts/math.sqrt(2*k*mean_s)
                # Known mean zero. Variance is exactly one for the discrete
                # empirical mixture over the saved network initializations.
                feature=values**4-6*values**2+3
                per_network=feature.mean(axis=1)
                conditional=(s*(1-6*s)).mean()/(2*k*mean_s**2)
                mixture_term=3*s.var()/mean_s**2
                expected=float(conditional+mixture_term)
                # Conditional simulation error assessed across network clusters.
                conditional_expected=s*(1-6*s)/(2*k*mean_s**2)+3*(s/mean_s-1)**2
                residual=per_network-conditional_expected
                # Measure Im(Sx Sy Sz)=single-occupancy projector/8 per channel
                # on fresh copies. This is not simultaneous spin measurement.
                product_counts=rng.binomial(k,2*s[:,None],size=(draws,shots))
                product_estimates=product_counts/(8*k**1.5*(mean_s/2)**1.5)
                product_per_network=product_estimates.mean(axis=1)
                product_conditional=s/(4*math.sqrt(k)*(mean_s/2)**1.5)
                product_residual=product_per_network-product_conditional
                width_results.append(dict(K=k,conditional_cumulant_average=float(conditional),
                                          neural_mixture_term=float(mixture_term),
                                          exact_empirical_mixture_cumulant=expected,
                                          estimated_cumulant=float(per_network.mean()),
                                          conditional_sampling_standard_error=float(residual.std(ddof=1)/math.sqrt(draws)),
                                          ordered_cubic_imag_expected=float(product_conditional.mean()),
                                          ordered_cubic_imag_estimated=float(product_per_network.mean()),
                                          ordered_cubic_sampling_standard_error=float(product_residual.std(ddof=1)/math.sqrt(draws)),
                                          independent_networks=draws,born_shots_per_network=shots))
                saved[f'width{width}_K{k}_network_fourth_features']=per_network
                task.advance()
        records.append(dict(hidden_width=width,projector_error=deviation,
                            mean_site_probability=float(pvalues.mean()),site_probability_sd=float(pvalues.std()),
                            mean_p_one_minus_p=mean_s,levels=width_results))
    return records,saved


def make_figure(output,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,4.2))
    for n in [2,3,4]:
        rows=[r for r in data['chiral']['records'] if r['order']==n]
        axes[0].loglog([r['cutoff'] for r in rows],[max(r['relative_error'],1e-16) for r in rows],'-o',label=f'Order {n}')
    axes[0].set(xlabel='Filled and empty modes per flavor',ylabel='Relative ordered-current error',title='Positive-level CAR convergence');axes[0].legend()
    for index,row in enumerate(data['neural']):
        levels=row['levels'];ks=np.array([r['K'] for r in levels]);offset=(index-.5)*.14
        axes[1].plot(ks,[r['exact_empirical_mixture_cumulant'] for r in levels],'-',label=f"Width {row['hidden_width']}: mixture")
        axes[1].errorbar(ks+offset,[r['estimated_cumulant'] for r in levels],yerr=[2*r['conditional_sampling_standard_error'] for r in levels],fmt='o')
        axes[1].plot(ks,[r['conditional_cumulant_average'] for r in levels],'--',alpha=.6)
    axes[1].set(xlabel='Channel count K',ylabel='Fourth cumulant at unit variance',title='Neural initialization changes scaling');axes[1].legend(fontsize=8)
    fits=data['fixed']['repeated_fits'];axes[2].errorbar(np.arange(1,len(fits)+1),[r['risk_reduction'] for r in fits],yerr=[2*r['test_standard_error'] for r in fits],fmt='o',label='Fitted fourth feature')
    axes[2].axhline(data['fixed']['exact_population_risk_reduction'],color='r',label='Population optimum');axes[2].axhline(0,color='gray',linewidth=.6)
    axes[2].set(xlabel='Independent training repeat',ylabel='Reduction in squared prediction risk',title='Measurement-label learning, K=2 vs 3');axes[2].legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/'current_results.png',dpi=180);fig.savefig(output/'current_results.pdf');plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--require-connected',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    src=ROOT/protocol['source']
    if hashlib.sha256(src.read_bytes()).hexdigest()!=protocol['source_sha256']:raise RuntimeError('O9 source hash mismatch')
    for path in [Path(__file__),HERE/'protocol.json',ROOT/'direct_wzw_progress.py',src]:
        (args.output/path.name).write_bytes(path.read_bytes())
    started=time.monotonic()
    with progress_run('Phase 2c physical current measurements','CAR moments, positive Born laws, independent O9 initializations',require_connected=args.require_connected) as progress:
        connected=progress.wait_connected(timeout=10)
        with progress.task('Independent CAR and Born derivation checks',total=2,unit='constructions') as task:
            chiral=chiral_checks(protocol);task.advance();commuting=commuting_checks();task.advance()
        fixed=fixed_measurements(protocol,progress,args.smoke)
        neural,arrays=neural_measurements(protocol,progress,args.smoke)
    data=dict(smoke=args.smoke,chiral=chiral,commuting=commuting,fixed=fixed,neural=neural,
              progress=dict(connected=connected,flush_ok=progress.flush_ok,status=progress.session_status),
              elapsed_seconds=time.monotonic()-started)
    (args.output/'results.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    np.savez_compressed(args.output/'neural_measurements.npz',**arrays)
    make_figure(args.output,data)
    manifest={str(p.relative_to(args.output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.iterdir() if p.is_file()}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(args.output),'progress':data['progress'],'fock_error':chiral['fock']['maximum_error'],
                      'exact_risk_gain':fixed['exact_population_risk_reduction'],'mmd':fixed['mmd']}))


if __name__=='__main__':main()
