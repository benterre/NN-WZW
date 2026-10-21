"""Port of historical bounded covariance calibration to current population banks."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
from pathlib import Path
import gc
import time
import numpy as np
from scipy.optimize import lsq_linear,brentq
from ensemble_adapter import HERE,sha
from population import PopulationBank
from run_study import freeze,jwrite,DATA,REGULATORS
from direct_wzw_progress import progress_run


def bounded_fit(bank,target,initial,indices,protocol):
    """Historical train_extrapolated.fit local step and acceptance, short budget.

    Current derivatives include every finite-neuron term. The restricted loss
    retains Omega=I/104, rather than renormalizing by the training subset size.
    Both loss and prior use the 1/2 convention throughout.
    """
    theta=np.asarray(initial).copy();p=len(theta);trajectory=[];values=[];calls=0
    begin=time.perf_counter();n=len(target);penalty=protocol["penalty"]
    status="iteration_budget"
    for it in range(protocol["iterations"]+1):
        value,jac=bank.evaluate(theta,jacobian=True);calls+=1
        a=jac[indices]/np.sqrt(n);r=(value-target)[indices]/np.sqrt(n)
        loss=.5*(r@r+penalty*(theta@theta));gradient=a.T@r+penalty*theta
        trajectory.append([it,loss,np.linalg.norm(r),np.linalg.norm(gradient),np.linalg.norm(theta)])
        values.append(value)
        if np.linalg.norm(gradient)<1e-11:status="gradient_tolerance";break
        if it==protocol["iterations"]:break
        cap=protocol["physical_step_cap"];bound=protocol["theta_bound"]
        lower=np.maximum(-cap,-bound-theta);upper=np.minimum(cap,bound-theta)
        # Freeze already-active coordinates only if the interval is nonempty;
        # BVLS requires strict bounds, and a physical box endpoint can still
        # admit motion back toward its interior.
        solution=lsq_linear(np.vstack([a,np.sqrt(penalty)*np.eye(p)]),
            np.r_[-r,-np.sqrt(penalty)*theta],bounds=(lower,upper),method="bvls",tol=1e-12,max_iter=200)
        if not solution.success:raise RuntimeError("Historical bounded local solve failed")
        accepted=False;fraction=1.
        for _ in range(25):
            candidate=theta+fraction*solution.x
            residual=(bank.evaluate(candidate)-target)[indices]/np.sqrt(n);calls+=1
            trial=.5*(residual@residual+penalty*candidate@candidate)
            if trial<=loss+1e-14*max(loss,1e-12):accepted=True;break
            fraction*=.5
        if not accepted:status="roundoff_or_constrained_stall";break
        theta=candidate
    return theta,np.asarray(trajectory),np.asarray(values),dict(seconds=time.perf_counter()-begin,
        forward_jacobian_calls=calls,status=status,iterations=it,prior_penalty=penalty,
        loss_convention="0.5 residual^T Omega residual + 0.5 lambda theta^T theta; Omega restricted I/104")


def ordinary(bank,target,initial,steps,S=None,transport=True,penalty=0.):
    p=len(initial);S=np.eye(p) if S is None else S
    zeta=np.linalg.solve(S,initial);n=len(target)
    initial_value,d0=bank.evaluate(initial,jacobian=True);a0=d0/np.sqrt(n)
    H=a0@a0.T;rate=.5/max(np.linalg.eigvalsh(H).max(),1e-20)
    predicted=(initial_value-target)/np.sqrt(n);trace=[];thetas=[];outputs=[];max_drift=0.
    for it in range(steps+1):
        theta=S@zeta;value,d=bank.evaluate(theta,jacobian=True);a=d/np.sqrt(n);r=(value-target)/np.sqrt(n)
        max_drift=max(max_drift,float(np.linalg.norm(a@a.T-H)/max(np.linalg.norm(H),1e-300)))
        trace.append([it,np.linalg.norm(r),np.linalg.norm(predicted),np.linalg.norm(r-predicted),max_drift])
        thetas.append(theta.copy());outputs.append(value)
        if it==steps:break
        gradient=a.T@r+penalty*theta
        dz=S.T@gradient
        metric=S.T@S if transport else np.eye(p)
        direction=np.linalg.solve(metric,dz)
        step=rate
        step=min(step,.02/max(np.max(abs(S@direction)),1e-300))
        accepted=False
        for _ in range(25):
            candidate=zeta-step*direction;physical=S@candidate
            if max(abs(physical))>.3:step*=.5;continue
            rr=(bank.evaluate(physical)-target)/np.sqrt(n)
            if rr@rr+penalty*physical@physical<=r@r+penalty*theta@theta+1e-15:
                accepted=True;break
            step*=.5
        if not accepted:break
        zeta=candidate
        predicted=predicted-step*H@predicted
    return np.asarray(trace),np.asarray(thetas),np.asarray(outputs)


def main():
    p=freeze();out=DATA/"calibration";out.mkdir(exist_ok=True)
    jwrite(out/"stage_protocol.json",dict(protocol_sha256=p["protocol_sha256"],source_sha256=sha(__file__),
        main_cases=[[r,L,0.] for r in REGULATORS for L in (256,4096)],
        starts=["canonical","0.02*frozen_direction_0","0.02*frozen_direction_1"],
        target="same independent continuum vector; unequal canonical finite biases retained",
        local_target="each model's own canonical output plus its frozen tangent displacement",
        historical_driver="level-rank-metric/same_theory/train_extrapolated.py:fit; bounded local least squares and actual-loss acceptance",
        actual_loss_metric="restricted I/104, half-loss convention"))
    rows=[];arrays={};controls=[];matched=[];start=time.perf_counter()
    with progress_run("Current W/C: short ensemble calibration",
        "Frozen local and common-continuum tasks; actual finite-law derivatives",close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        with reporter.task("Frozen calibration settings",total=6,unit="settings") as task:
            for r in ("symmetric","exponential","smooth-ir"):
                for L in (256,4096):
                    banks={n:PopulationBank(n,r,0.,L) for n in ("W","C")}
                    desired=1.05*max(np.linalg.norm(b.evaluate()-b.reference)/np.sqrt(104) for b in banks.values())
                    for name,b in banks.items():
                        zero=np.zeros(b.n_parameters)
                        initial_value,d=b.evaluate(zero,jacobian=True)
                        starts=[zero]+[.02*np.array(v) for v in p["frozen_unit_directions"][name][:2]]
                        # Only match initial observable magnitudes when feasible
                        # in the SAME box and against the SAME target/metric.
                        direction=np.ones(b.n_parameters)
                        f=lambda x:np.linalg.norm(b.evaluate(direction*x)-b.reference)/np.sqrt(104)-desired
                        grid=np.linspace(-.3,.3,61);scores=np.array([f(x) for x in grid])
                        roots=[brentq(f,grid[j],grid[j+1]) for j in range(60) if scores[j]*scores[j+1]<0]
                        matched.append(dict(name=name,regulator=r,L=L,desired_RMS=desired,
                            feasible=bool(roots),initial_uniform_gain=min(roots,key=abs) if roots else None,
                            attainable_sampled_RMS_range=[float(scores.min()+desired),float(scores.max()+desired)]))
                        if roots:starts.append(np.full(b.n_parameters,min(roots,key=abs)))
                        for si,initial in enumerate(starts):
                            start_value,start_jac=b.evaluate(initial,jacobian=True)
                            final,trajectory,ys,detail=bounded_fit(b,b.reference,initial,p["train_real"],p)
                            value,dend=b.evaluate(final,jacobian=True);key=f"{name}_{r}_L{L}_start{si}"
                            arrays[key+"_trajectory"]=trajectory;arrays[key+"_outputs"]=ys;arrays[key+"_theta"]=final
                            arrays[key+"_initial_theta"]=initial;arrays[key+"_D_initial"]=start_jac;arrays[key+"_D_final"]=dend
                            row=dict(name=name,regulator=r,L=L,alpha=0.,start=si,
                                start_type=("canonical" if si==0 else "matched" if si==3 else "frozen_perturbed"),
                                initial_theta=initial,theta=final,aggregate_RMS=float(np.linalg.norm(value-b.reference)/np.sqrt(104)),
                                train_RMS=float(np.linalg.norm((value-b.reference)[p["train_real"]])/np.sqrt(len(p["train_real"]))),
                                held_RMS=float(np.linalg.norm((value-b.reference)[p["held_real"]])/np.sqrt(len(p["held_real"]))),
                                initial_train_RMS=float(np.linalg.norm((start_value-b.reference)[p["train_real"]])/np.sqrt(len(p["train_real"]))),
                                initial_held_RMS=float(np.linalg.norm((start_value-b.reference)[p["held_real"]])/np.sqrt(len(p["held_real"]))),
                                initial_aggregate_RMS=float(np.linalg.norm(b.evaluate(initial)-b.reference)/np.sqrt(104)),
                                sectors=b.sector_errors(value),**detail)
                            rows.append(row)
                        # Local and coordinate controls are deliberately separate
                        # from calibration to a common continuum target.
                        direction=np.array(p["frozen_unit_directions"][name][0])
                        local=[]
                        for amplitude in p["local_amplitudes"]:
                            target=initial_value-amplitude*d@direction
                            tr,thetas,ys=ordinary(b,target,zero,p["local_gradient_steps"])
                            key=f"{name}_{r}_L{L}_local{amplitude:g}"
                            arrays[key+"_trace"]=tr;arrays[key+"_theta"]=thetas;arrays[key+"_outputs"]=ys
                            norm0=max(np.linalg.norm((initial_value-target)/np.sqrt(104)),1e-300)
                            local.append(dict(amplitude=amplitude,
                                maximum_linear_prediction_error_relative_to_initial=float(tr[:,3].max()/norm0),
                                maximum_kernel_drift=float(tr[:,4].max()),
                                final_residual_RMS=float(tr[-1,1])))
                        S=np.diag(np.geomspace(.2,5,b.n_parameters))
                        target=initial_value-.001*d@direction
                        t0,e0,y0=ordinary(b,target,zero,40,penalty=p["penalty"])
                        t1,e1,y1=ordinary(b,target,zero,40,S,True,penalty=p["penalty"])
                        t2,e2,y2=ordinary(b,target,zero,40,S,False,penalty=p["penalty"])
                        key=f"{name}_{r}_L{L}_coordinate"
                        arrays[key+"_baseline_theta"]=e0;arrays[key+"_transported_theta"]=e1;arrays[key+"_wrong_metric_theta"]=e2
                        controls.append(dict(name=name,regulator=r,L=L,local=local,
                            transported_max_parameter_difference=float(np.max(abs(e0-e1))),
                            transported_max_output_difference=float(np.max(abs(y0-y1))),
                            identity_reset_final_parameter_difference=float(np.linalg.norm(e0[-1]-e2[-1])),
                            identity_reset_final_output_difference=float(np.linalg.norm(y0[-1]-y2[-1])/np.sqrt(104))))
                    jwrite(out/"fits.json",rows);jwrite(out/"local_controls.json",controls);jwrite(out/"matched_initial_attempts.json",matched)
                    np.savez_compressed(out/"trajectories.npz",**arrays)
                    print(dict(regulator=r,L=L,canonical_final_RMS={n:next(x["aggregate_RMS"] for x in rows if x["name"]==n and x["regulator"]==r and x["L"]==L and x["start"]==0) for n in ("W","C")}),flush=True)
                    del banks;gc.collect();task.advance()
    jwrite(out/"lifecycle.json",dict(seconds=time.perf_counter()-start,relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=="__main__":main()
