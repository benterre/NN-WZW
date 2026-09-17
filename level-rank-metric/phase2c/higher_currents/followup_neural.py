"""Fresh actual-neural-mixture learning and ordered two-site CAR measurements."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.special import comb
from run_currents import (HERE,ROOT,FeatureNetwork,progress_run,fourth_feature,
                          dpp_two_site_probabilities,second_quantization,pauli)


def fourier_matrix(l):
    return np.exp(2j*np.pi*np.outer(np.arange(l),np.arange(l))/l)/math.sqrt(l)


def initialize_probabilities(n,seedbase,protocol,progress,description,two_site=False):
    l=protocol['L'];m=protocol['rank'];h=protocol['hidden_width'];v=fourier_matrix(l)
    values=[]
    with progress.task(description,total=n,unit='networks') as task:
        for i in range(n):
            p=v@FeatureNetwork(l,m,h,seedbase+i).projector()@v.conj().T
            values.append(p[:2,:2] if two_site else p[0,0].real)
            task.advance()
    return np.array(values)


def conditional_moments(probabilities,k,sbar,noise,order=8):
    """Conditional noisy charge moments for each supplied neural probability."""
    u=np.asarray(probabilities);b=np.arange(k+1)
    masses=comb(k,b)[None,:]*u[:,None]**b*(1-u[:,None])**(k-b)
    difference=(b[:,None]-b[None,:])/math.sqrt(2*k*sbar)
    raw=[np.einsum('ij,ik,jk->i',masses,masses,difference**n) for n in range(order+1)]
    answer=[]
    for n in range(order+1):
        value=np.zeros(len(u))
        for j in range(0,n+1,2):
            gaussian=math.factorial(j)/(2**(j//2)*math.factorial(j//2))*noise**j
            value+=math.comb(n,j)*gaussian*raw[n-j]
        answer.append(value/(1+noise*noise)**(n/2))
    return np.array(answer)


def empirical_risk(probabilities,sbar,noise):
    means=[];variances=[]
    for k in [2,3]:
        m=conditional_moments(probabilities,k,sbar,noise).mean(axis=1)
        mean=m[4]-6*m[2]+3
        variance=m[8]-12*m[6]+42*m[4]-36*m[2]+9-mean*mean
        means.append(mean);variances.append(variance)
    delta=means[1]-means[0];v=np.mean(variances)+delta*delta/4
    slope=delta/(2*v);intercept=-slope*np.mean(means)
    return dict(means=means,variances=variances,risk_reduction=float(delta*delta/(4*v)),
                coefficients=[float(intercept),float(slope)])


def draw_feature(probabilities,k,sbar,noise,shots,rng):
    u=probabilities[:,None]
    count=rng.binomial(k,u,size=(len(u),shots))-rng.binomial(k,u,size=(len(u),shots))
    z=count/math.sqrt(2*k*sbar)
    x=(z+rng.normal(0,noise,z.shape))/math.sqrt(1+noise*noise)
    return fourth_feature(x)


def training_followup(protocol,sbar,reference,progress,smoke=False):
    repeats=1 if smoke else protocol['repeats'];ntrain=128 if smoke else protocol['train_networks_per_class']
    ntest=512 if smoke else protocol['test_networks_per_class'];noise=protocol['detector_noise_sd']
    results=[];arrays={}
    for repeat in range(repeats):
        train=[];test=[]
        for index,k in enumerate(protocol['channels']):
            offset=repeat*100000+index*30000
            pu=initialize_probabilities(ntrain,protocol['training_seed_base']+offset,protocol,progress,f'Repeat {repeat+1} K{k}: training initializations')
            qu=initialize_probabilities(ntest,protocol['test_seed_base']+offset,protocol,progress,f'Repeat {repeat+1} K{k}: fresh held-out initializations')
            rng=np.random.default_rng(protocol['test_seed_base']+offset+80000)
            train.append(draw_feature(pu,k,sbar,noise,protocol['train_shots'],rng))
            test.append(draw_feature(qu,k,sbar,noise,protocol['test_shots'],rng))
            arrays[f'repeat{repeat}_K{k}_train_probabilities']=pu
            arrays[f'repeat{repeat}_K{k}_test_probabilities']=qu
        f=np.concatenate([x.ravel() for x in train]);y=np.repeat([-1.,1.],len(train[0].ravel()))
        coeff=np.linalg.lstsq(np.column_stack([np.ones(len(f)),f]),y,rcond=None)[0]
        reductions=[];reference_reductions=[];per_class=[]
        for index,k in enumerate(protocol['channels']):
            label=2*index-1
            gain=(1-(coeff[0]+coeff[1]*test[index]-label)**2).mean(axis=1)
            exact_coeff=np.array(reference['coefficients'])
            refgain=(1-(exact_coeff[0]+exact_coeff[1]*test[index]-label)**2).mean(axis=1)
            reductions.append(gain);reference_reductions.append(refgain)
            arrays[f'repeat{repeat}_K{k}_test_network_risk_reductions']=gain
            per_class.append(float(gain.mean()))
        result=dict(repeat=repeat,coefficients=coeff.tolist(),risk_reduction=float(np.mean(per_class)),
                    network_cluster_standard_error=float(math.sqrt(sum(x.var(ddof=1)/len(x) for x in reductions))/2),
                    empirical_reference_coefficients_test_gain=float(np.mean([x.mean() for x in reference_reductions])),
                    train_networks_per_class=ntrain,test_networks_per_class=ntest,
                    training_shots_per_network=protocol['train_shots'],test_shots_per_network=protocol['test_shots'])
        results.append(result)
    return results,arrays


def gaussian_fock_density(c):
    """Independent finite CAR density via diagonal-mode Bernoulli occupations."""
    values,vectors=np.linalg.eigh(c);n=len(c);density=np.zeros((1<<n,1<<n),complex)
    for state in range(1<<n):
        occupied=[j for j in range(n) if state>>j&1]
        probability=np.prod([values[j] if j in occupied else 1-values[j] for j in range(n)])
        v=np.zeros(1<<n,complex)
        for subset in itertools.combinations(range(n),len(occupied)):
            index=sum(1<<j for j in subset)
            v[index]=np.linalg.det(vectors[np.ix_(subset,occupied)])
        density+=probability*np.outer(v,v.conj())
    return density


def two_site_fock_check(c):
    density=gaussian_fock_density(np.kron(np.eye(2),c))
    e0=np.diag([1.,0.]);e1=np.diag([0.,1.]);t=pauli()
    ops=[second_quantization(np.kron(t[a],e)).toarray() for a,e in [(0,e0),(1,e0),(0,e1),(1,e1)]]
    z1=second_quantization(np.kron(t[2],e1)).toarray()
    third=np.trace(density@ops[0]@ops[1]@z1)
    fourth=np.trace(density@ops[0]@ops[1]@ops[2]@ops[3])
    pair=lambda i,j:np.trace(density@ops[i]@ops[j])
    connected=fourth-pair(0,1)*pair(2,3)-pair(0,2)*pair(1,3)-pair(0,3)*pair(1,2)
    r=abs(c[0,1])**2
    return dict(third_error=float(abs(third+1j*r/4)),fourth_error=float(abs(connected-(r/8-r*r/4))),
                density_trace_error=float(abs(np.trace(density)-1)),minimum_density_eigenvalue=float(np.linalg.eigvalsh(density).min()))


def sample_q(c,shots,rng):
    probabilities=dpp_two_site_probabilities(c)
    if probabilities.min() < -1e-12:raise ValueError('negative physical Born probability')
    sites=np.array([[0,0],[1,0],[0,1],[1,1]])
    first=sites[rng.choice(4,shots,p=probabilities)]
    second=sites[rng.choice(4,shots,p=probabilities)]
    # Q=S_z(0)S_z(1), two commuting measurements.
    differences=first-second
    return (differences[:,0]*differences[:,1]/4).mean()


def two_site_followup(protocol,progress,smoke=False):
    n=128 if smoke else protocol['two_site_networks'];shots=protocol['two_site_shots_per_independent_group']
    c=initialize_probabilities(n,protocol['two_site_seed_base'],protocol,progress,'Independent O9 states for mixed two-site products',two_site=True)
    r=np.abs(c[:,0,1])**2;conditional_pair=-r/2
    fock=[two_site_fock_check(matrix) for matrix in c[:8]]
    qa=[];qb=[];rng=np.random.default_rng(protocol['two_site_seed_base']+9000000)
    with progress.task('Independent Born groups for mixed cumulants',total=n,unit='networks') as task:
        for matrix in c:
            qa.append(sample_q(matrix,shots,rng));qb.append(sample_q(matrix,shots,rng));task.advance()
    qa=np.array(qa);qb=np.array(qb);q=(qa+qb)/2
    # Product of independent shot groups is conditionally unbiased.
    conditional_fourth=-q/4-qa*qb
    variance_estimate=n/(n-1)*(np.mean(qa*qb)-qa.mean()*qb.mean())
    population_variance=float(conditional_pair.var())
    records=[]
    for k in [2,3,8]:
        third=-float(r.mean())/(4*math.sqrt(k));third_estimate=float(q.mean())/(2*math.sqrt(k))
        cond=float(np.mean(r/8-r*r/4))/k;mixture=cond+population_variance
        cond_est=float(conditional_fourth.mean())/k;mixture_est=cond_est+variance_estimate
        records.append(dict(K=k,ordered_cubic_imag_expected=third,ordered_cubic_imag_estimate=third_estimate,
                            ordered_cubic_sampling_se=float(np.std(q-conditional_pair,ddof=1)/math.sqrt(n)/(2*math.sqrt(k))),
                            average_conditional_connected_fourth=cond,mixture_fourth_expected=mixture,
                            average_conditional_fourth_estimate=cond_est,mixture_fourth_estimate=mixture_est,
                            conditional_fourth_sampling_se=float(np.std(conditional_fourth-(r/8-r*r/4),ddof=1)/math.sqrt(n)/k)))
    return dict(networks=n,shots_per_independent_group=shots,records=records,
                conditional_pair_variance=population_variance,estimated_conditional_pair_variance=float(variance_estimate),
                fock_checks=fock,maximum_fock_error=max(max(x['third_error'],x['fourth_error']) for x in fock)),dict(two_site_covariances=c,two_site_q_group_a=qa,two_site_q_group_b=qb)


def make_figure(output,results,reference):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6.5,4))
    ax.errorbar(np.arange(1,len(results)+1),[r['risk_reduction'] for r in results],yerr=[2*r['network_cluster_standard_error'] for r in results],fmt='o',label='Trained on neural-mixture data')
    ax.axhline(reference['risk_reduction'],color='r',label='Saved-mixture reference optimum');ax.axhline(0,color='gray',linewidth=.7)
    ax.set(xlabel='Independent training and test repeat',ylabel='Squared-risk reduction',title='Fresh O9 initialization mixtures, K=2 versus 3');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/'neural_mixture_learning.png',dpi=180);fig.savefig(output/'neural_mixture_learning.pdf');plt.close(fig)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--smoke',action='store_true');parser.add_argument('--require-connected',action='store_true');args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);protocol=json.loads((HERE/'followup_protocol.json').read_text())
    calibration=HERE/protocol['calibration_npz']
    if hashlib.sha256(calibration.read_bytes()).hexdigest()!=protocol['calibration_sha256']:raise RuntimeError('calibration hash mismatch')
    if hashlib.sha256((HERE/'run_currents.py').read_bytes()).hexdigest()!=protocol['run_currents_sha256']:raise RuntimeError('helper source hash mismatch')
    source=ROOT/'level-rank-metric/phase2b/source/nnwzw/blocks/subspace.py'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=protocol['neural_source_sha256']:raise RuntimeError('O9 source hash mismatch')
    for path in [Path(__file__),HERE/'run_currents.py',HERE/'followup_protocol.json',source,ROOT/'direct_wzw_progress.py']:(args.output/path.name).write_bytes(path.read_bytes())
    u=np.load(calibration)[protocol['calibration_array']];sbar=float(np.mean(u*(1-u)))
    reference=empirical_risk(u,sbar,protocol['detector_noise_sd']);started=time.monotonic()
    with progress_run('Phase 2c neural-prior follow-up','Fresh O9 initialization learning and ordered two-site CAR products',require_connected=args.require_connected) as progress:
        connected=progress.wait_connected(timeout=10)
        learning,arrays=training_followup(protocol,sbar,reference,progress,args.smoke)
        ordered,mixed_arrays=two_site_followup(protocol,progress,args.smoke);arrays.update(mixed_arrays)
    gains=np.array([r['risk_reduction'] for r in learning])
    results=dict(smoke=args.smoke,calibrated_mean_p_one_minus_p=sbar,empirical_reference=reference,learning=learning,
                 mean_gain=float(gains.mean()),between_repeat_se=float(gains.std(ddof=1)/math.sqrt(len(gains))) if len(gains)>1 else None,
                 two_site=ordered,progress=dict(connected=connected,flush_ok=progress.flush_ok,status=progress.session_status),elapsed_seconds=time.monotonic()-started)
    (args.output/'results.json').write_text(json.dumps(results,indent=2)+'\n');np.savez_compressed(args.output/'arrays.npz',**arrays)
    make_figure(args.output,learning,reference)
    (args.output/'manifest.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.iterdir() if p.is_file()},indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),mean_gain=results['mean_gain'],reference_gain=reference['risk_reduction'],fock_error=ordered['maximum_fock_error'],progress=results['progress'])))


if __name__=='__main__':main()
