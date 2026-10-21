"""Fresh current-population response spectra, accessibility and finite controls."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import gc
import json
from pathlib import Path
import time
import numpy as np
from scipy.linalg import subspace_angles
from ensemble_adapter import geometry,sha,HERE,engineering_factor
from population import PopulationBank
from run_study import freeze,jwrite,DATA,REGULATORS,PATTERNS,POSITIONS
from direct_wzw_progress import progress_run


def relative_norm(x,y):
    return float(np.linalg.norm(x)/max(np.linalg.norm(y),1e-300))


def run(protocol,reporter):
    out=DATA/"geometry";out.mkdir(exist_ok=True)
    # Sources and actual settings are bound before this numerical stage.
    jwrite(out/"stage_protocol.json",dict(protocol_sha256=protocol["protocol_sha256"],
        source_sha256={p.name:sha(p) for p in [Path(__file__),HERE/"population.py"]},
        metric="Omega=I/104; M=I; errors propagated from independent radial orders"))
    cases=[("continuum","continuum",np.inf,0.)]
    cases += [(f"{r}_Gaussian",r,np.inf,0.) for r in REGULATORS]
    cases += [(f"{r}_L{L}_a{a:g}",r,L,a) for r in REGULATORS for L in (256,4096)
              for a in protocol["alpha_centres"]]
    summary=[];arrays={}
    for idx,(label,reg,L,alpha) in enumerate(cases):
        if label=="continuum":reg="symmetric"
        banks={n:PopulationBank(n,reg,alpha,L,order="continuum" if label=="continuum" else 40)
               for n in ("W","C")}
        local={};bases={};low_bases={};decomps={}
        for n,b in banks.items():
            value,d=b.evaluate(jacobian=True)
            if label=="continuum":
                error=0.;low_d=d;low=None
            else:
                low=PopulationBank(n,reg,alpha,L,order=24)
                low_value,low_d=low.evaluate(jacobian=True)
                error=float(np.linalg.norm((d-low_d)/np.sqrt(len(value)),2))
            row,u,projection,perp,vt,s=geometry(d,b.reference-value,error)
            bases[n]=u;decomps[n]=(u,vt,s)
            ul,sl,_=np.linalg.svd(low_d/np.sqrt(len(value)),full_matrices=False)
            low_bases[n]=ul[:,:u.shape[1]]
            row["integration_range_check"]=dict(order24_rank_at_order40_threshold=int(np.sum(sl>row["rank_threshold"])),
                fixed_rank_max_subspace_angle_degrees=float(np.max(np.degrees(subspace_angles(u,low_bases[n])))) if u.shape[1] else None,
                fixed_rank_projector_Frobenius_change=float(np.linalg.norm(u@u.T-low_bases[n]@low_bases[n].T)))
            row.update(name=n,fields=b.fields,width="infinity" if np.isinf(L) else L,alpha=alpha,
                continuum_residual_RMS=float(np.linalg.norm(value-b.reference)/np.sqrt(len(value))),
                sectors=b.sector_errors(value),column_norms=np.linalg.norm(d/np.sqrt(len(value)),axis=0).tolist())
            arrays[label+"_"+n+"_y"]=value;arrays[label+"_"+n+"_reference"]=b.reference
            arrays[label+"_"+n+"_D"]=d;arrays[label+"_"+n+"_D_order24"]=low_d
            arrays[label+"_"+n+"_U"]=u;arrays[label+"_"+n+"_target_projection"]=projection
            arrays[label+"_"+n+"_accessible_observable_projection"]=u@projection
            arrays[label+"_"+n+"_minimum_parameter_displacement"]=vt.T@(projection/s)
            arrays[label+"_"+n+"_target_perpendicular"]=perp
            arrays[label+"_"+n+"_resolved_Vt"]=vt
            arrays[label+"_"+n+"_resolved_singular_values"]=s
            row["resolved_mode_field_content"]=[dict(mode=k+1,
                largest_parameter_components=[dict(field=b.fields[j],weight=float(v[j]))
                    for j in np.argsort(abs(v))[::-1][:5]]) for k,v in enumerate(vt)]
            family_columns={}
            for family in ("JJ","JJJ","JJJJ","TT","TJ","TJJ"):
                wanted=[]
                for pi,pat in enumerate(PATTERNS):
                    key="TT" if pat==("T","T") else "TJ" if pat[0]=="T" and len(pat)==2 else "TJJ" if pat[0]=="T" else "J"*len(pat)
                    if key==family:wanted.extend(range(4*pi,4*pi+4))
                if wanted:
                    ix=np.r_[wanted,np.array(wanted)+52]
                    family_columns[family]=np.linalg.norm(d[ix]/np.sqrt(104),axis=0).tolist()
            row["field_column_family_norms"]=family_columns
            half=max(1,len(s)//2)
            row["fast_slow_target_weight"]=dict(convention="first floor(rank/2), at least one, versus remaining resolved modes in descending singular order",
                fast=float(np.sum(row["target_mass"][:half])),slow=float(np.sum(row["target_mass"][half:])),
                inaccessible=row["inaccessible_fraction"])
            if label=="continuum" and row["continuum_residual_RMS"]<1e-10:
                row.update(target_status="zero continuum residual to roundoff; normalized target alignment is undefined",
                    target_mass=[],inaccessible_fraction=None,accessible_projection_parameter_cost=0.,
                    cost_attains_full_target=True,fast_slow_target_weight=dict(fast=None,slow=None,inaccessible=None))
            # Analytic gain derivatives checked by two central differences.
            fd_errors=[]
            for h in protocol["finite_difference_theta_steps"]:
                cols=[0,len(b.fields)-1] if n=="C" else list(range(len(b.fields)))
                fd=np.column_stack([(b.evaluate(np.eye(len(b.fields))[j]*h)-
                                     b.evaluate(-np.eye(len(b.fields))[j]*h))/(2*h) for j in cols])
                fd_errors.append(dict(step=h,columns=cols,relative_error=relative_norm(fd-d[:,cols],d[:,cols])))
            row["gain_finite_difference_checks"]=fd_errors
            nearby=[]
            for j,direction in enumerate(protocol["frozen_unit_directions"][n]):
                for amplitude in protocol["nearby_theta_amplitudes"]:
                    nv,nd=b.evaluate(np.asarray(direction)*amplitude,jacobian=True)
                    nearby_error=0. if low is None else float(np.linalg.norm((nd-low.evaluate(np.asarray(direction)*amplitude,jacobian=True)[1])/np.sqrt(len(value)),2))
                    nr,*_=geometry(nd,b.reference-nv,nearby_error)
                    nearby.append(dict(direction=j,amplitude=amplitude,rank=nr["rank"],
                        rank_threshold=nr["rank_threshold"],singular_values=nr["singular_values"]))
            row["nearby_points"]=nearby
            # Coordinate transport of the full output operator.
            S=np.diag(np.geomspace(.2,5,b.n_parameters));a=d/np.sqrt(len(value))
            H=a@a.T;dz=a@S;transported=dz@np.linalg.solve(S.T@S,dz.T)
            row["coordinate_control"]=dict(S_diagonal=np.diag(S).tolist(),
                transported_relative_kernel_error=relative_norm(transported-H,H),
                identity_reset_relative_kernel_change=relative_norm(dz@dz.T-H,H))
            if label!="continuum":
                da=[];diffs=[]
                for h in protocol["alpha_difference_steps"]:
                    plus=PopulationBank(n,reg,alpha+h,L);minus=PopulationBank(n,reg,alpha-h,L)
                    diffs.append((plus.evaluate()-minus.evaluate())/(2*h))
                    del plus,minus
                da=diffs[-1];err_a=float(np.linalg.norm(diffs[0]-diffs[1])/np.sqrt(len(value)))
                augmented=np.column_stack([d,da])
                ag,*_=geometry(augmented,b.reference-value,max(error,err_a))
                row["alpha_response"]=dict(column_metric=1.,column_norm=float(np.linalg.norm(da)/np.sqrt(len(value))),
                    step_change_indicator=err_a,augmented_rank=ag["rank"],augmented_threshold=ag["rank_threshold"],
                    gaussian_expected_zero=bool(np.isinf(L)),
                    alpha_column_outside_gain_range=float(np.linalg.norm(da/np.sqrt(len(value))-u@(u.T@(da/np.sqrt(len(value)))))))
                arrays[label+"_"+n+"_D_alpha"]=da
            local[n]=row
            del low
        uW,uC=bases["W"],bases["C"]
        pair=dict(case=label,regulator=reg,L="infinity" if np.isinf(L) else L,alpha=alpha,
            models=local,principal_angles_degrees=np.degrees(subspace_angles(uW,uC)).tolist(),
            W_outside_C_frobenius=float(np.linalg.norm(uW-uC@(uC.T@uW))),
            C_outside_W_frobenius=float(np.linalg.norm(uC-uW@(uW.T@uC))),
            order24_fixed_rank_W_outside_C=float(np.linalg.norm(low_bases["W"]-low_bases["C"]@(low_bases["C"].T@low_bases["W"]))),
            order24_fixed_rank_C_outside_W=float(np.linalg.norm(low_bases["C"]-low_bases["W"]@(low_bases["W"].T@low_bases["C"]))),
            canonical_pair_distance_RMS=float(np.linalg.norm(banks["W"].evaluate()-banks["C"].evaluate())/np.sqrt(104)))
        # Export the C direction with greatest first-order inaccessibility to W.
        if uC.shape[1]:
            away=uC-uW@(uW.T@uC)
            _,_,right=np.linalg.svd(away,full_matrices=False)
            coeff=right[0];direction=uC@coeff
            u,vt,s=decomps["C"];theta_direction=vt.T@(coeff/s)
            arrays[label+"_extra_C_observable_direction"]=direction
            arrays[label+"_extra_C_parameter_direction"]=theta_direction
            tests=[]
            for theta_norm in (.01,.001,.0001):
                t=theta_norm/max(np.linalg.norm(theta_direction),1e-300)
                actual=(banks["C"].evaluate(t*theta_direction)-banks["C"].evaluate())/np.sqrt(104)
                tests.append(dict(theta_norm=theta_norm,displacement_scale=t,
                    relative_linearization_error=relative_norm(actual-t*direction,t*direction),
                    actual_fraction_outside_W=float(np.linalg.norm(actual-uW@(uW.T@actual))**2/max(actual@actual,1e-300))))
            pair["extra_C_direction"]=dict(inaccessible_fraction_in_W=float(np.linalg.norm(direction-uW@(uW.T@direction))**2),
                parameter_norm=float(np.linalg.norm(theta_direction)),shrinking_tests=tests,
                coordinate_order="104 scaled realified coordinates, pattern then position; exported in NPZ")
        summary.append(pair);jwrite(out/"results.json",summary)
        np.savez_compressed(out/"arrays.npz",**arrays)
        print(json.dumps({"case":label,"ranks":[local[n]["rank"] for n in ("W","C")],
            "thresholds":[local[n]["rank_threshold"] for n in ("W","C")],
            "pair_distance":pair["canonical_pair_distance_RMS"]}),flush=True)
        del banks;gc.collect()
        reporter_task.advance()
    return summary


def main():
    global reporter_task
    protocol=freeze();start=time.perf_counter()
    count=4+len(REGULATORS)*2*len(protocol["alpha_centres"])
    with progress_run("Current W/C: population response geometry",
        "Fresh finite-law Jacobians, range tests, coordinate transport and alpha columns",close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task("Analyze frozen operating points",total=count,unit="points") as reporter_task:
            result=run(protocol,reporter)
    jwrite(DATA/"geometry/lifecycle.json",dict(seconds=time.perf_counter()-start,
        relay_connected=connected,relay_flush_ok=reporter.flush_ok,cases=len(result)))


if __name__=="__main__":main()
