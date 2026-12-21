"""Fresh high-width extension after disclosed lower-width variance diagnostics.
All four new banks are retained. No empirical response normalization is allowed.
"""
from pathlib import Path
import sys,json,hashlib,datetime,time
import numpy as np
from finitegrade_neural_response import SubstitutedPhysicalProbe,matrix,empirical_modes,mean_modes,F,load_systems,transports,relative

ROOT=Path(__file__).resolve().parent
UPGRADE=(Path(__file__).resolve().parent / '../../../section5_compression_and_fusion/NNWZW_Section5_Upgrade_20261104')

def evaluate(coefficients,alphas,normalizer,xs):
    raw=np.stack([np.array([[x**(alpha+n) for n in range(coefficients.shape[1])] for x in xs])@cf for cf,alpha in zip(coefficients,alphas)])
    return raw.transpose(1,2,0)@normalizer

def run():
    out=ROOT/'highwidth_frozen';out.mkdir(exist_ok=True)
    if (out/'PROTOCOL.json').exists():raise RuntimeError('Preserve prior frozen run.')
    files=[Path(__file__),ROOT/'finitegrade_neural_response.py',ROOT/'neural_mode_substitution.py',ROOT.parent/'construction/finite_probe.py']
    spec=dict(status='FROZEN highwidth extension; all lowerwidth outcomes already known',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              width=524288,seeds=[940331,940332,940333,940334],regulator=dict(epsilon=.02,lower=.001,upper=400.,R=1.,S=.5),
              reason='Chosen from disclosed lowerwidth empiricalvariance, not favorable highwidth outcomes; no rejection/replacement.',
              grade=2,x0=.2,domain=[.1,.4],normalization='exactCAR finitegrade referenceFrobeniusmatrix atx0 only; no measuredneural normalization',
              source_hashes={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
              accuracy_reporting='report both 5% and10%maxnodephysical tolerances plusaggregateRRMS; no gate silentlychanged')
    (out/'PROTOCOL.json').write_text(json.dumps(spec,indent=2)+'\n')
    start=time.perf_counter();probes=[SubstitutedPhysicalProbe(n) for n in ['su2_3','su3_2']]
    systems=load_systems();a,b,p=systems
    # The actual physical phi maps originate in this task's certified KZ tensor
    # bases. Check the residues rather than silently assuming equivalent bases.
    sys.path.insert(0,str(UPGRADE/'src'))
    from compression_v2 import ReducedTask
    basis_checks=[]
    for name,expected,mm in [('su2_3',a,8),('su3_2',b,6)]:
        physical=ReducedTask(name,mm,6,depth=2)
        delta=max(float(abs(np.asarray(physical.kz[k])-expected[k]).max()) for k in ['residue_0','residue_1'])
        assert delta<1e-12,(name,delta)
        basis_checks.append(dict(side=name,physical_phi_output_KZ_basis_vs_public_certified_residues_max=delta))
    x0=.2;xs=np.array(sorted(set(np.linspace(.105,.395,30).tolist()+[.1,.2,.25,.4])))
    f0=x0**(1/6)*(1-x0)**(1/3);P0=f0*p;fx=xs**(1/6)*(1-xs)**(1/3)
    normalizers=[np.linalg.inv(matrix(q,q.reference,[x0])[0]) for q in probes]
    alphas=[np.array([r[1] for r in q.channels]) for q in probes]
    refcf=[np.stack([q.reference[r[0]] for r in q.channels]) for q in probes]
    exact=[transports(system,xs,x0=x0) for system in [a,b]]
    ref=[evaluate(cf,aa,n,xs) for cf,aa,n in zip(refcf,alphas,normalizers)]
    def pairing(U):
        values=np.einsum('n,nji,jk,nkl->nil',fx,U[0],p,U[1]);return dict(RRMS=float(np.linalg.norm(values-P0)/np.sqrt(len(xs))/np.linalg.norm(P0)),max_node_relative=float(max(np.linalg.norm(v-P0)/np.linalg.norm(P0) for v in values)))
    arrays=dict(x=xs,P=p,P0=P0,source_reference_coefficients=refcf[0],target_reference_coefficients=refcf[1],source_alphas=alphas[0],target_alphas=alphas[1],source_normalizer=normalizers[0],target_normalizer=normalizers[1],source_full_KZ=exact[0],target_full_KZ=exact[1],source_CAR_grade2=ref[0],target_CAR_grade2=ref[1])
    np.savez(out/'REFERENCE.npz',**arrays)
    rows=[]
    for seed in spec['seeds']:
        bank=F.sample_frequencies(spec['width'],seed,lo=.001,hi=400.,eps=.02);gamma=empirical_modes(bank)
        cf=[np.stack([q.coefficients(gamma)[r[0]] for r in q.channels]) for q in probes]
        U=[evaluate(c,aa,n,xs) for c,aa,n in zip(cf,alphas,normalizers)]
        errors=[]
        for q,u,v,w in zip(probes,U,ref,exact):
            maxerr=float(max(np.linalg.norm(y-z)/np.linalg.norm(z) for y,z in zip(u,w)))
            errors.append(dict(side=q.name,native_to_CAR_grade2_RRMS=relative(u,v),native_to_fullKZ_RRMS=relative(u,w),native_to_fullKZ_max_node_relative=maxerr,passes_5percent_maxnode=maxerr<=.05,passes_10percent_maxnode=maxerr<=.10))
        path=out/f'L{spec["width"]}_seed{seed}.npz'
        np.savez(path,x=xs,Gamma=gamma,source_native=U[0],target_native=U[1],source_coefficients=cf[0],target_coefficients=cf[1],source_alphas=alphas[0],target_alphas=alphas[1],source_normalizer=normalizers[0],target_normalizer=normalizers[1],P=p,P0=P0)
        rows.append(dict(L=spec['width'],seed=seed,response_path=path.name,errors=errors,flat_pairing_defect=pairing(U),p_sha256=hashlib.sha256(bank['p'].tobytes()).hexdigest(),phi_sha256=hashlib.sha256(bank['phi'].tobytes()).hexdigest()))
    result=dict(status='COMPLETED_ALL_FOUR_FRESH_BANKS_RETAINED',protocol=spec,basis_checks=basis_checks,
                construction='Fixedphysical chargedRiesz ket/bra polynomials fromreference Fock coefficients; substituteactualangularneuralmodes, conditionalWickorder eachside, crosspairwithdeterminant exteriorGram. No KZ responseusedasneuralcoefficient.',
                readout_warning='x powers are declared gradeevolution weights; this is finitegrade angularsewing, not barepointfourpointfunction.',
                rows=rows,reference_flat_pairing_defect=pairing(ref),elapsed_seconds=time.perf_counter()-start)
    (out/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':run()
