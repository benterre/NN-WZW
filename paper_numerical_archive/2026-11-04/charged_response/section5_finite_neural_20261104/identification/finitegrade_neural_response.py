"""Frozen fresh-bank finite-grade charged angular-neural response matrices.

The coefficient contractions are actual finite-L Berezin mode moments. The
grade powers are declared Sugawara mode-evolution readouts, not an assertion
that the bare pointwise parent four-point function is an individual block.
"""
from pathlib import Path
import sys,json,hashlib,datetime,time
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'section5_capstone_20261104/design_probe'))
from paired_covector import load_systems,transports
from neural_mode_substitution import SubstitutedPhysicalProbe,empirical_modes,mean_modes,relative
import finite_probe as F

def matrix(probe,coefficients,xs):
    # Input curve: [Frobenius channel, x, invariant tensor component].
    return probe.curve(coefficients,xs).transpose(1,2,0)

def run():
    output=ROOT/'finitegrade_frozen';output.mkdir(exist_ok=True)
    protocol_path=output/'PROTOCOL.json'
    if protocol_path.exists():raise RuntimeError('Preserve existing frozen run; do not overwrite.')
    sources=[Path(__file__),ROOT/'neural_mode_substitution.py',ROOT.parent/'construction/finite_probe.py']
    protocol=dict(status='FROZEN before fresh neural bank outcomes; exploratory development known',
                  utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  widths=[32768,131072],seeds=[930221,930222,930223,930224],
                  epsilon=.02,lower=.001,upper=400.,R=1.,S=.5,grade=2,x0=.2,
                  domain=[.1,.4],evaluation='30fixednodes .105..395 plus .1,.2,.25,.4',
                  normalization='right multiply by inverse exactCAR finitegradeFrobeniusmatrix atx0; no empirical/neural normalization',
                  preparation='source outgoing invariantcovector ell; target incoming stateP0^-1ell; each is a fixedlinearcombination of charged Riesz polynomials',
                  physical_scope='grade-diagonal angularneural sewing readout, notbarepointfourpointfunction orallgradetheorem',
                  source_hashes={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
    started=time.perf_counter();xs=np.array(sorted(set(np.linspace(.105,.395,30).tolist()+[.1,.2,.25,.4])))
    probes=[SubstitutedPhysicalProbe(n) for n in ['su2_3','su3_2']]
    a,b,p=load_systems();x0=.2;fx=xs**(1/6)*(1-xs)**(1/3);f0=x0**(1/6)*(1-x0)**(1/3);P0=f0*p
    exactU=[transports(system,xs,x0=x0) for system in [a,b]]
    normalizers=[np.linalg.inv(matrix(probe,probe.reference,[x0])[0]) for probe in probes]
    referenceU=[matrix(probe,probe.reference,xs)@n for probe,n in zip(probes,normalizers)]
    reference_errors=[dict(side=probe.name,RRMS=relative(u,k),max_node_relative=max(float(np.linalg.norm(v-w)/np.linalg.norm(w)) for v,w in zip(u,k))) for probe,u,k in zip(probes,referenceU,exactU)]
    def pairing_error(ua,ub):
        paired=np.einsum('n,nji,jk,nkl->nil',fx,ua,p,ub)
        return dict(RRMS=float(np.linalg.norm(paired-P0)/np.sqrt(len(xs))/np.linalg.norm(P0)),max_node_relative=float(max(np.linalg.norm(v-P0)/np.linalg.norm(P0) for v in paired)))
    ref_pair=pairing_error(*referenceU)
    gamma_mean=mean_modes(.02,400.)
    regulatedU=[matrix(probe,probe.coefficients(gamma_mean),xs)@n for probe,n in zip(probes,normalizers)]
    rows=[]
    np.savez(output/'REFERENCE.npz',x=xs,P=p,P0=P0,source_KZ=exactU[0],target_KZ=exactU[1],source_CAR_grade2=referenceU[0],target_CAR_grade2=referenceU[1],source_normalizer=normalizers[0],target_normalizer=normalizers[1],Gamma_regulated_mean=gamma_mean)
    for L in protocol['widths']:
        for seed in protocol['seeds']:
            bank=F.sample_frequencies(L,seed,lo=.001,hi=400.,eps=.02);gamma=empirical_modes(bank)
            U=[matrix(probe,probe.coefficients(gamma),xs)@n for probe,n in zip(probes,normalizers)]
            errors=[]
            for probe,u,ref,kz,reg in zip(probes,U,referenceU,exactU,regulatedU):
                errors.append(dict(side=probe.name,native_to_CAR_grade2_RRMS=relative(u,ref),native_to_fullKZ_RRMS=relative(u,kz),native_to_fullKZ_max_node_relative=float(max(np.linalg.norm(v-w)/np.linalg.norm(w) for v,w in zip(u,kz))),native_to_regulatedGaussian_RRMS=relative(u,reg)))
            path=output/f'L{L}_seed{seed}.npz'
            np.savez(path,x=xs,p=bank['p'],phi=bank['phi'],Gamma=gamma,source_native=U[0],target_native=U[1])
            rows.append(dict(L=L,seed=seed,errors=errors,flat_pairing_defect=pairing_error(*U),response_path=path.name,
                             native_source_basepoint=np.array(U[0][np.where(xs==x0)[0][0]]).tolist() if False else 'stored in NPZ; not renormalized'))
    record=dict(status='COMPLETED_NO_BANK_OR_SEED_EXCLUSIONS',protocol=protocol,
                reference_grade2_vs_fullKZ=reference_errors,reference_grade2_flat_pairing_defect=ref_pair,
                regulatedGaussian_flat_pairing_defect=pairing_error(*regulatedU),
                rows=rows,elapsed_seconds=time.perf_counter()-started,
                claim_boundary='actual finite-L charged angularmode polynomial readouts; source/target preparationcoefficients can be imposed by fixedlinearcombinations. ApproximateKZ/duality is measured, notassumed; no exactfiniteL orallgradepointcorrelator identity.')
    (output/'RESULTS.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'reference_errors':reference_errors,'reference_pairing':ref_pair,'rows':rows,'elapsed_seconds':record['elapsed_seconds']},indent=2))

if __name__=='__main__':run()
