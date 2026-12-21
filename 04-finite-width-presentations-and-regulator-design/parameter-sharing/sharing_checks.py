"""Independent numerical checks and summaries for the sharing appendix study."""
from fractions import Fraction as F
from itertools import product
from functools import lru_cache
import gzip
import json
import math
import numpy as np
import sharing_study as s
from spectral import SpectralLaw
from algebra import build_theory
from moments import FiniteMomentEngine
from gaussian_paths import GaussianReadoutEvaluator

def native_checks(progress):
    from native_graph import self_test,evaluate_dag_native
    result=dict(independent_native_arithmetic=self_test())
    arrays={};rows=[]
    jobs=[('W','SSI')]+[('C',v) for v in ('SSI','SIS','ISS','III')]
    with progress.task('Actual three-point native/reference equality',total=len(jobs),unit='graphs') as task:
        for side,law in jobs:
            record=s.graph_record(side,'TTT',law);point=(.4+.2j,-.1+.3j,.21-.43j)
            options=dict(ir=.03,uv=20.,epsilon=.2,regulator='symmetric',order=24)
            a=s.SharingRadial([.5,1.44],point,**options)
            b=s.SharingRadial([.5,1.44],point,**options)
            py,meta_py=s.evaluate_dag(record['graph'],a)
            native,meta_native=evaluate_dag_native(record['graph'],b,prepared=s.native_plan(side,'TTT',law))
            bounds=meta_py['roundoff_indicator']+meta_native['roundoff_indicator']
            passed=bool(np.all(abs(py-native)<=bounds+1e-12))
            assert passed
            key=side+'_'+law;arrays[key+'_python']=py;arrays[key+'_native']=native;arrays[key+'_bounds']=bounds
            rows.append(dict(side=side,law=law,within_combined_arithmetic_bounds=passed,
                max_relative_coefficient_change=float(np.max(abs(py-native)/np.maximum(1,abs(py)))),
                native_provenance=meta_native['native_provenance']))
            task.advance()
    result['actual_graphs']=rows;s.jwrite(s.OUT/'native_verification.json',result)
    np.savez_compressed(s.OUT/'native_verification.npz',**arrays)

def boundary_checks(progress,workers=4):
    positions=np.load(s.OUT/'positions.npz')['primary']
    configs=[(a,0.) for a in np.linspace(-1.5,1.5,49)]
    configs,coarse,_=s.batch_run(configs,'R3',positions,['TT'],'zero_boundary_order24',progress,workers,24)
    _,fine,_=s.batch_run(configs,'R3',positions,['TT'],'zero_boundary_order40',progress,workers,40)
    rows=[]
    for key,coefficients in fine.items():
        for width in (64,256,1024,4096):
            error=s.scores(coefficients,width,positions);i=int(np.argmin(error))
            a=np.polynomial.polynomial.polyval(1/width,coefficients[:,i])
            b=np.polynomial.polynomial.polyval(1/width,coarse[key][:,i])
            rows.append(dict(key=key,L=width,alpha=float(configs[i,0]),epsilon_B=0.,
                selection_error=float(error[i]),sensitivity=float(np.sqrt(np.mean(abs((a-b)*(positions[:,0]-positions[:,1])**4/.9)**2)))))
    s.jwrite(s.OUT/'zero_boundary_checks.json',dict(records=rows,alpha_grid=configs[:,0],orders=[24,40],
        scope='All three profiles equal one at epsilon=0 on the fixed finite annulus. This is not a continuum limit. No selected parameter is changed.'))

def search_basin_audit():
    protocol=json.loads((s.OUT/'protocol.json').read_text());rows=[]
    for regulator in s.REGULATORS:
        with np.load(s.OUT/(regulator+'_selection_bank.npz')) as bank:
            configs=bank['configs'];positions=bank['positions']
            aa=np.linspace(-1.5,1.5,13);ee=np.unique(np.r_[np.geomspace(1e-4,.2,13),protocol['matched_epsilon'][regulator]])
            lookup={tuple(v):i for i,v in enumerate(configs)}
            indexes=np.array([[lookup[(a,e)] for e in ee] for a in aa])
            for side in ('W','C'):
                for law in s.laws(side):
                    key=side+'_TT_'+law.id
                    for width in s.WIDTHS[regulator]:
                        error=s.scores(bank[key],width,positions)
                        coarse=error[indexes];best=float(np.min(coarse))
                        for i,j in product(range(len(aa)),range(len(ee))):
                            near=coarse[max(0,i-1):i+2,max(0,j-1):j+2]
                            if coarse[i,j]>np.min(near) or coarse[i,j]>1.5*best+.01:continue
                            local=(abs(configs[:,0]-aa[i])<=.125+1e-12)&(configs[:,1]>0)
                            local &= abs(np.log(np.maximum(configs[:,1],1e-300)/ee[j]))<=np.log(.2/1e-4)/24+1e-12
                            indexes_local=np.where(local)[0];winner=indexes_local[np.argmin(error[indexes_local])]
                            rows.append(dict(regulator=regulator,side=side,law=law.id,L=width,
                                coarse_alpha=float(aa[i]),coarse_epsilon=float(ee[j]),coarse_error=float(coarse[i,j]),
                                retained_local_settings=int(np.sum(local)),local_best_alpha=float(configs[winner,0]),
                                local_best_epsilon=float(configs[winner,1]),local_best_error=float(error[winner]),
                                refined=bool(np.sum(local)>1)))
    s.jwrite(s.OUT/'search_basin_audit.json',dict(records=rows,all_competitive_coarse_basins_have_local_refinement=all(r['refined'] for r in rows),
        definition='A coarse local minimum no more than 1.5 times its law/width coarse best plus .01. All law/width refinements are pooled and evaluated for every law.'))

def elementary_checks(progress):
    protocol=json.loads((s.OUT/'protocol.json').read_text())
    eps=protocol['matched_epsilon']['R3']
    positions=np.load(s.OUT/'positions.npz')['primary'][:2]
    variables=[('s','b'+str(a),d) for a in range(5) for d in range(2)]
    variables += [(k,'g'+str(a),d) for a in range(15) for k in ('p','q') for d in range(2)]
    arrays={};summary=[]
    jobs=list(product(s.LAWS,(0.,.5,1.),range(2)))
    with progress.task('Full elementary joint covariance matrices',total=len(jobs),unit='settings') as task:
        for law,alpha,pi in jobs:
            point=positions[pi]
            matrix=np.zeros((2,len(variables),len(variables)),complex)
            for mode in range(2):
                chosen=point if mode==0 else np.array([point[0],point[0]])
                evaluator=s.LabelledGaussian(chosen,law,alpha,ir=.01,uv=1000,epsilon=eps,regulator='symmetric',order=40)
                for i,(k,sid,d) in enumerate(variables):
                    for j,(q,tid,e) in enumerate(variables):
                        same_scalar=k==q=='s' and (sid==tid or law.amplitudes=='shared')
                        same_ghost=k!='s' and q!='s' and sid==tid
                        if same_scalar or same_ghost:
                            label=(tuple(sorted(((k,sid,d,0),(q,tid,e,1)))),F(1))
                            matrix[mode,i,j]=evaluator.labelled_pair(label,subtract=False)
            spectral=SpectralLaw(alpha,eps,.01,1000,'symmetric',40)
            z,w=point
            diagonal_phi=2*spectral.radial_integral(-1,0,abs(z-w))
            if law.amplitudes=='independent' or law.phases=='independent':mixed_phi=0j
            elif law.frequencies=='shared':mixed_phi=complex(diagonal_phi)
            else:
                mixed_phi=2*spectral.radial_integral(alpha-1,0,abs(z))*spectral.radial_integral(alpha-1,0,abs(w))/spectral.L
                mixed_s=-2*np.exp(-1j*(np.angle(z)+np.angle(w)))*spectral.radial_integral(alpha,1,abs(z))*spectral.radial_integral(alpha,1,abs(w))/spectral.L
                np.testing.assert_allclose(matrix[0,0,2],mixed_s,rtol=2e-11,atol=2e-11)
            key=f'{law.id}_a{alpha:g}_p{pi}'
            arrays[key]=matrix
            arrays[key+'_phi']=np.array([diagonal_phi,mixed_phi],complex)
            # p=-beta, q=-gamma: the two minus signs cancel in all covariances.
            ghost=matrix[:,10:,10:]
            forbidden=[]
            for i,(k,sid,d) in enumerate(variables[10:]):
                for j,(q,tid,e) in enumerate(variables[10:]):
                    if sid!=tid or k==q:forbidden.append(abs(ghost[:,i,j]))
            maximum_forbidden=float(np.max(forbidden))
            assert maximum_forbidden<1e-10
            summary.append(dict(law=law.id,alpha=alpha,point=pi,
                cross_scalar_s=complex(matrix[0,0,2]),coincident_cross_scalar_s=complex(matrix[1,0,2]),
                maximum_forbidden_ghost_covariance=maximum_forbidden,
                maximum_scalar_ghost_covariance=float(np.max(abs(matrix[:,:10,10:]))),
                diagonal_phi=complex(diagonal_phi),mixed_phi=complex(mixed_phi)))
            task.advance()
    np.savez_compressed(s.OUT/'elementary_joint_covariances.npz',positions=positions,**arrays)
    s.jwrite(s.OUT/'elementary_joint_covariances.json',dict(records=summary,variables=variables,
        modes=['cross insertion z,w','coincident z,z'],conventions='s=-i partial phi; p=-beta; q=-gamma; d counts further holomorphic derivatives',
        normal_order='ISS same-insertion mixed scalar covariance is subtracted from the elementary Wick polynomial; arrays preserve the raw covariance, not zeroed conditional fluctuations.',
        ghost_amplitudes='b,c independent across pairs; beta and gamma within each pair retain coupled amplitudes and their common frequency'))

def run_checks(progress):
    protocol=json.loads((s.OUT/'protocol.json').read_text())
    phase=[];baseline=[]
    pairs=np.load(s.OUT/'positions.npz')['three'][:2,:2]
    jobs=list(product(s.REGULATORS,(0.,.5,1.),range(2)))
    with progress.task('SU(6) parent phase correction',total=len(jobs),unit='settings') as task:
        theory=build_theory(6,1)
        for regulator,alpha,pi in jobs:
            law=SpectralLaw(alpha,protocol['matched_epsilon'][regulator],.01,1000,s.REGULATORS[regulator],40)
            shared=FiniteMomentEngine(law,scalar_phase_mode='shared')
            independent=FiniteMomentEngine(law,scalar_phase_mode='independent')
            point=pairs[pi];d=point[0]-point[1]
            ca=shared.coefficients([theory.stress]*2,point)
            cb=independent.coefficients([theory.stress]*2,point)
            for width in (256,4096):
                observed=np.polynomial.polynomial.polyval(1/width,ca-cb)
                predicted=5*4*law.L/(2*width)*np.exp(-4j*np.angle(d))*law.radial_integral(3-2*alpha,4,2*abs(d))
                phase.append(dict(regulator=regulator,alpha=alpha,L=width,point=pi,
                    observed=complex(observed),predicted=complex(predicted),difference=float(abs(observed-predicted)),
                    relative_difference=float(abs(observed-predicted)/max(1,abs(predicted)))))
                np.testing.assert_allclose(observed,predicted,rtol=2e-10,atol=1e-7)
            task.advance()
    jobs=list(product(('W','C'),('TT','J3J3','J1J2J3','TTT')))
    with progress.task('Retained independent readout quadrature comparison',total=len(jobs),unit='readouts') as task:
        for side,name in jobs:
            saved=s.independent_readout(side, name, s.OUT)
            # Build the independent baseline with the paper's standard readout compiler.
            namepoints=np.load(s.OUT/'positions.npz')['three'][:2,:len(s.PATTERNS[name])]
            for alpha,eps,uv in ((.0,.3,3.8),(.5,.15,20.),(.85,.2,1000.)):
                values,_=s.evaluate(side,name,s.BYID['SSI'],namepoints,[alpha],eps,'R3',order=32,ir=.01,uv=uv)
                for pi,point in enumerate(namepoints):
                    radial=s.GaussianRadial([alpha],point,ir=.01,uv=uv,epsilon=eps,regulator='symmetric',order=32)
                    old_values,_=s.evaluate_dag(saved['graph'],radial)
                    old_values*=saved['factor']
                    for width in (64,4096):
                        a=np.polynomial.polynomial.polyval(1/width,values[:,:,pi])[0]
                        b=np.polynomial.polynomial.polyval(1/width,old_values)[0]
                        factor=s.scale(name,point)
                        change=float(abs((a-b)*factor))
                        baseline.append(dict(side=side,name=name,alpha=alpha,epsilon_B=eps,uv=uv,L=width,point=pi,
                            current=complex(a),independent_retained=complex(b),scaled_change=change))
                        np.testing.assert_allclose(a,b,rtol=2e-9,atol=1e-7)
            task.advance()
    s.jwrite(s.OUT/'phase_and_independent_checks.json',dict(phase_correction=phase,independent_readout_quadrature=baseline,
        phase_formula='(s(s-1) I_alpha / (2L)) exp(-4i arg(z-w)) integral R p^(3-2alpha) J4(4p|z-w|) dp; s=5 for SU(6) parent only',
        scope='No scalar-phase parent identity is substituted for the complete same-parent coset stress. New graph uses CachedRadialEvaluator quadrature; retained graph uses existing SpectralLaw distinct panels and endpoint integration-by-parts. No statistical sampling; discrepancies are integration/arithmetic sensitivity.'))

def budget_supplement():
    data=np.load(s.OUT/'R3_selected_predictions.npz');configs=data['configs'];positions=data['positions']
    eps=json.loads((s.OUT/'protocol.json').read_text())['matched_epsilon']['R3']
    rows=[]
    for alpha,base_width in product((0.,.5,1.),(320,4000)):
        independent_width=base_width*38//80
        assert independent_width*80==base_width*38
        ci=np.where((configs[:,0]==alpha)&(configs[:,1]==eps))[0].item()
        row=dict(alpha=alpha,epsilon_B=eps,baseline_L=base_width,independent_L=independent_width,
            total_random_real_variables=base_width*38)
        for law,width in (('SSI',base_width),('III',independent_width)):
            coefficients=data['C_TT_'+law+'_coefficients'][:,ci]
            values=np.polynomial.polynomial.polyval(1/width,coefficients)
            q=values*(positions[:,0]-positions[:,1])**4/.9
            row[law+'_selection_error']=float(np.sqrt(np.mean(abs(q[:64]-1)**2)))
            row[law+'_validation_error']=float(np.sqrt(np.mean(abs(q[64:]-1)**2)))
        rows.append(row)
    s.jwrite(s.OUT/'parameter_budget_comparison.json',dict(records=rows,
        scope='Exact original independent-variable budget matching at fixed alpha and saved epsilon; reuse exact width polynomials; no equal-runtime claim, no extra tuning.'))
