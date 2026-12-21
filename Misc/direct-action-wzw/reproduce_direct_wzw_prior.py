"""Read-only reproduction of the prior NN-WZW compact fit and noncompact claim.

Independent routes use explicit node loops, literal leave-block masks, a local
linear solve for finite-element gradients, closed SU(2) exponentials, and Wick
contractions of an exactly integrated finite-dimensional Gaussian diagnostic.
This diagnostic is a different (free tangent) model, not a WZW measurement.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OFFSETS = ((1,0),(0,1),(1,1),(2,0),(0,2),(2,1),(1,2),(2,2))


def encode(obj):
    if isinstance(obj, np.ndarray): return encode(obj.tolist())
    if isinstance(obj, np.generic): return encode(obj.item())
    if isinstance(obj, complex): return {"real":encode(obj.real),"imag":encode(obj.imag)}
    if isinstance(obj, float) and not np.isfinite(obj): return None
    if isinstance(obj, dict): return {str(k):encode(v) for k,v in obj.items()}
    if isinstance(obj, (list,tuple)): return [encode(v) for v in obj]
    return obj


def decode(obj):
    if isinstance(obj, dict):
        if set(obj)=={"real","imag"}: return complex(obj["real"],obj["imag"])
        return {k:decode(v) for k,v in obj.items()}
    if isinstance(obj,list): return [decode(v) for v in obj]
    return obj


def pack(z):
    return np.concatenate((np.real(z),np.imag(z)))


def raw_loop_measurements(a,meta,block):
    n=meta["surface_metadata"]["n"]
    rotations=np.exp(-2j*np.asarray(meta["surface_metadata"]["frame_angles"]))
    t=a["stress"]*rotations
    chains,samples=a["phase"].shape
    cross=np.zeros((chains,samples,len(OFFSETS)),complex)
    mean=np.zeros((chains,samples),complex)
    for j in range(n):
        for i in range(n):
            left=2*(j*n+i)
            mean+=t[...,left]/(n*n)
            for p,(di,dj) in enumerate(OFFSETS):
                right=2*(((j+dj)%n)*n+(i+di)%n)
                cross[...,p]+=t[...,left]*t[...,right]/(n*n)
    phase=a["phase"]
    def statistic(mask):
        denominator=sum(phase[mask])
        one=sum(mean[mask]*phase[mask])/denominator
        return np.array([sum(cross[...,p][mask]*phase[mask])/denominator-one*one
                         for p in range(len(OFFSETS))])
    full=statistic(np.ones(phase.shape,bool))
    replicas=[]
    for chain in range(chains):
        for start in range(0,samples,block):
            mask=np.ones(phase.shape,bool)
            mask[chain,start:start+block]=False
            replicas.append(statistic(mask))
    replicas=np.array(replicas)
    centered=np.array([pack(x) for x in replicas])
    centered-=centered.mean(axis=0)
    covariance=np.zeros((2*len(OFFSETS),)*2)
    for row in centered:
        covariance+=(len(replicas)-1)/len(replicas)*np.outer(row,row)
    return full,replicas,covariance


def independent_fit(full,replicas,covariance,z):
    # A one-parameter normal equation, independently of the old whitened solver.
    eig,vec=np.linalg.eigh((covariance+covariance.T)/2)
    use=eig>eig[-1]*1e-8
    inverse=(vec[:,use]/eig[use])@vec[:,use].T
    x=pack(1/(2*z**4)); y=pack(full)
    normal=x@inverse@x
    coefficient=float(x@inverse@y/normal)
    replicas_c=np.array([x@inverse@pack(v)/normal for v in replicas])
    error=float(np.sqrt((len(replicas)-1)/len(replicas)*sum((replicas_c-replicas_c.mean())**2)))
    residual=y-coefficient*x
    chisq=float(residual@inverse@residual)
    diagonal=np.diag(1/np.maximum(np.diag(covariance),np.finfo(float).tiny))
    diag_c=float(x@diagonal@y/(x@diagonal@x))
    ordinary_c=float(x@y/(x@x))
    return {"coefficient":coefficient,"error":error,"chi2":chisq,
            "dof":int(use.sum()-1),"reduced_chi2":chisq/(use.sum()-1),
            "covariance_rank":int(use.sum()),"covariance_dimension":len(y),
            "jackknife_blocks":len(replicas),"structural_rank_bound":len(replicas)-1,
            "eigenvalues":eig,"retained_condition_number":eig[-1]/eig[use][0],
            "discarded_residual":vec[:,~use].T@residual,
            "diagonal_covariance_coefficient_diagnostic_only":diag_c,
            "ordinary_least_squares_coefficient_diagnostic_only":ordinary_c}


def assemble(a):
    # Solve the affine interpolation problem separately on every triangle.
    count=len(a["surface_vertices"]); faces=a["surface_faces"]
    grad=np.zeros((len(faces),3,2)); areas=np.zeros(len(faces))
    stiffness=np.zeros((count,count)); mass=np.zeros(count)
    for f,(nodes,xy) in enumerate(zip(faces,a["surface_face_coords"])):
        inverse=np.linalg.inv(np.column_stack((np.ones(3),xy)))
        grad[f]=inverse[1:,:].T
        area=abs(np.linalg.det(np.column_stack((xy[1]-xy[0],xy[2]-xy[0]))))/2
        areas[f]=area
        for i,u in enumerate(nodes):
            mass[u]+=area/3
            for j,v in enumerate(nodes):
                stiffness[u,v]+=area*np.dot(grad[f,i],grad[f,j])
    return grad,areas,stiffness,mass


def free_tangent_diagnostic(a,meta):
    grad,areas,stiffness,mass=assemble(a)
    n=meta["surface_metadata"]["n"]; level=meta["level"]
    eigenvalues,eigenvectors=np.linalg.eigh(stiffness)
    keep=eigenvalues>eigenvalues[-1]*1e-12
    covariance=(eigenvectors[:,keep]*(8*np.pi/level/eigenvalues[keep]))@eigenvectors[:,keep].T
    derivative=np.zeros((len(a["surface_faces"]),len(a["surface_vertices"])),complex)
    alpha=meta["surface_metadata"]["frame_angles"]
    for f,nodes in enumerate(a["surface_faces"]):
        for local,node in enumerate(nodes):
            derivative[f,node]=(grad[f,local,0]-1j*grad[f,local,1])/2*np.exp(-1j*alpha[f])
    contraction=derivative@covariance@derivative.T
    # Three independent algebra components; T=-k/4 sum_a(d_z x_a)^2.
    exact=3*level**2/8*contraction**2
    tt=[]
    for di,dj in OFFSETS:
        terms=[]
        for j in range(n):
            for i in range(n):
                terms.append(exact[2*(j*n+i),2*(((j+dj)%n)*n+(i+di)%n)])
        tt.append(np.mean(terms))
    z=np.asarray([complex(*o)/n*meta["surface_metadata"]["length"] for o in OFFSETS])
    effective=2*z**4*np.array(tt)
    x=pack(1/(2*z**4)); y=pack(tt); coef=float(x@y/(x@x))
    return {"status":"SPECIFIC_ANSATZ_FALSIFIED",
            "scope":"Pure planar quartic ansatz at the old eight n=4 offsets, even for the exactly integrated free tangent finite-element diagnostic. This is not finite-level WZW evidence.",
            "action":"S=k/(16*pi) sum_a x_a^T L x_a; Euclidean constant mode projected out",
            "stress":"T=-k/4 sum_a (D_z x_a)^2, the same bare coefficient as old code",
            "covariance":"C=(8*pi/k)*L^+; TT_conn=3*k^2/8*(D_z C D_z^T)^2",
            "precision_rank":int(keep.sum()),"vertex_count":len(stiffness),
            "separations":z,"exact_TT":tt,"effective_quartic_coefficient":effective,
            "real_coefficient_range":[float(effective.real.min()),float(effective.real.max())],
            "maximum_imaginary_coefficient":float(max(abs(effective.imag))),
            "ordinary_fit_coefficient":coef,
            "relative_quartic_residual_norm":float(np.linalg.norm(y-coef*x)/np.linalg.norm(y)),
            "monte_carlo_error":0.0,"assumptions":["free tangent model","constant mode removed","same finite-element triangles","Wick identity"]}


def noncompact_reproduction(a,saved):
    grad,areas,stiffness,mass=assemble(a)
    root_mass=1/np.sqrt(mass)
    operator=root_mass[:,None]*stiffness*root_mass[None,:]
    eig,vec=np.linalg.eigh(operator)
    feature=root_mass*vec[:,1]
    gradient=np.array([sum(grad[f,i]*feature[v] for i,v in enumerate(nodes))
                       for f,nodes in enumerate(a["surface_faces"])])
    energy=sum(area*np.dot(g,g) for area,g in zip(areas,gradient))
    amplitudes=np.array(saved["amplitudes"]); level=3
    actions=-level/(16*np.pi)*amplitudes**2*energy
    h=np.diag([.5,-.5]); b=np.array([[0,.5],[.5,0]])
    r=np.array([[0,.5],[-.5,0]])
    metric=np.array([[-np.trace(x@y) for y in (h,b,r)] for x in (h,b,r)])
    # Independent matrix path: g_s=diag(exp(sf/2),exp(-sf/2)), derivatives by
    # centered real coordinate differences, compared with A_mu=s df H.
    errors=[]
    for amplitude in (1.,2.,4.):
        f=0; x=float(feature[a["surface_faces"][f]].mean()); eps=1e-6
        g=np.diag(np.exp(amplitude*x*np.array([.5,-.5])))
        for d in range(2):
            plus=np.diag(np.exp(amplitude*(x+eps*gradient[f,d])*np.array([.5,-.5])))
            minus=np.diag(np.exp(amplitude*(x-eps*gradient[f,d])*np.array([.5,-.5])))
            numeric=np.linalg.solve(g,(plus-minus)/(2*eps))
            errors.append(np.max(abs(numeric-amplitude*gradient[f,d]*h)))
    return {"status":"DERIVED_UNDER_STATED_ASSUMPTIONS",
            "scope":"The inherited Euclidean real SL(2,R) contour with bilinear form -tr and positive k has an analytically unbounded real action; ordinary positive Euclidean sampling is not justified.",
            "family":"g_s=diag(exp(s*f/2),exp(-s*f/2)); A_mu=s*(partial_mu f)*diag(1,-1)/2",
            "wz_reason":"All Maurer-Cartan components commute, so Gamma=0 exactly.",
            "finite_element_energy":energy,"level":level,"amplitudes":amplitudes,
            "actions":actions,"saved_action_max_error":float(max(abs(actions-saved["kinetic_action"]))),
            "metric_eigenvalues":np.linalg.eigvalsh(metric),"direct_matrix_derivative_max_error":float(max(errors)),
            "zero_mode":{"status":"DERIVED_UNDER_STATED_ASSUMPTIONS","argument":"For the intended action and a measure BOTH invariant under global left multiplication, fixing one group value factors out the infinite Haar volume of SL(2,R). Constant maps have zero action but that measure-zero submanifold alone would not prove divergence. The old logarithm-interpolation regulator does not preserve this symmetry exactly, so this zero-mode argument is for the invariant theory, separate from the explicit negative-gradient direction. A justified quotient or IR prescription may still define selected invariant observables."},
            "sign_reversal":"Reversing the invariant form makes the compact rotation generator R the negative direction. Signature remains indefinite.",
            "does_not_establish":["impossibility of a different integration cycle","H3+ model","universal-cover sectors","noncompact correlators","AdS/CFT"]}


def independent_observable_replay(a,meta):
    grad,areas,_,_=assemble(a)
    weights=a["weights"][0,0]
    x=np.einsum('va,aij->vij',a["nn_features"]@weights,a["matrix_generators"])
    def exp_su2(v):
        angle=np.sqrt(max(0.,(-np.trace(v@v)/2).real))
        return np.cos(angle)*np.eye(2)+np.sinc(angle/np.pi)*v
    fields=np.array([exp_su2(v) for v in x])
    bary=([[1/3]*3] if meta["triangle_order"]==1 else
          [[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
    kinetic=0.; tensors=[]; currents=[]
    eps=1e-5
    for f,nodes in enumerate(a["surface_faces"]):
        differential=np.array([sum(grad[f,i,d]*x[v] for i,v in enumerate(nodes)) for d in range(2)])
        tf=[]; kin=[]; jf=[]
        for b in bary:
            v=sum(b[i]*x[node] for i,node in enumerate(nodes)); g=exp_su2(v)
            maurer=np.array([g.conj().T@(exp_su2(v+eps*dx)-exp_su2(v-eps*dx))/(2*eps)
                             for dx in differential])
            kin.append(sum(np.trace(m@m).real for m in maurer))
            az=(maurer[0]-1j*maurer[1])/2
            tf.append(meta["level"]/2*np.trace(az@az))
            jf.append(-meta["level"]*az)
        kinetic-=meta["level"]/(8*np.pi)*areas[f]*np.mean(kin)
        tensors.append(np.mean(tf))
        currents.append(np.mean(jf,axis=0))
    angles=np.sqrt(np.maximum(0.,-np.einsum('vij,vji->v',x,x).real/2))
    loghaar=sum(2*np.log(np.sinc(angles/np.pi)))
    return {"status":"NUMERICALLY_SUPPORTED_IN_TESTED_REGIME",
            "scope":"One archived SU(2) configuration, independently exponentiated and differentiated by centered finite differences.",
            "field_max_error":float(np.max(abs(fields-a["field"][0,0]))),
            "kinetic_abs_error":float(abs(kinetic-a["kinetic"][0,0])),
            "stress_max_error":float(max(abs(np.array(tensors)-a["stress"][0,0]))),
            "haar_log_density_error":float(abs(loghaar-a["log_measure"][0,0])),
            "current_max_error":float(np.max(abs(np.array(currents)-a["current"][0,0]))),
            "finite_difference_step":eps,"central_charge_normalization_checked":False}


def run(out):
    start=time.perf_counter()
    import torch
    torch.set_num_threads(1)
    report={"experiment_id":"prior_failure_reproduction_v1","device":"cpu",
            "command":"python reproduce_direct_wzw_prior.py --output output/direct_wzw_followup/prior_reproduction.json",
            "versions":{"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__},
            "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"runs":[]}
    for folder in ("smoke","su2_long"):
        base=ROOT/"output"/"direct_wzw"/folder
        summary=decode(json.loads((base/"summary.json").read_text()))
        row=summary["runs"][0]
        path=base/row["raw_file"]
        with np.load(path,allow_pickle=False) as archive: a={k:archive[k] for k in archive.files if k!="metadata_json"}; meta=json.loads(str(archive["metadata_json"].item()))
        z=np.asarray(row["measurements"]["separations"])
        fits=[]
        for block in (row["block_size"],row["block_size"]//2):
            full,reps,cov=raw_loop_measurements(a,meta,block)
            fit=independent_fit(full,reps,cov,z); fit["block_size"]=block
            fits.append(fit)
        saved_tt=row["measurements"]["tt"]
        full,reps,cov=raw_loop_measurements(a,meta,row["block_size"])
        from audit_direct_wzw import _audit_archive
        audit=_audit_archive(path,row,summary["source_sha256"],1e-9,True,False)
        source_hash_match={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected
                           for name,expected in summary["source_sha256"].items()}
        result={"folder":folder,"status":"SPECIFIC_ANSATZ_FALSIFIED",
                "scope":"Reproduced failure of the old bare planar quartic fit; neither this nor software audits establishes the underlying continuum model.",
                "archive":str(path.relative_to(ROOT)),"archive_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                "metadata":meta,"independent_loop":{"correlator_max_error":float(np.max(abs(full-np.asarray(saved_tt["estimate"])))),
                "replica_max_error":float(np.max(abs(reps-np.asarray(saved_tt["jackknife_replicas"])))),
                "covariance_max_error":float(np.max(abs(cov-np.asarray(saved_tt["covariance"])))),
                "fit_coefficient_error":abs(fits[0]["coefficient"]-row["quartic_fit"]["c_estimate"]),
                "fit_error_error":abs(fits[0]["error"]-row["quartic_fit"]["c_error"])},
                "fits":fits,"saved_rejection_reasons":row["quartic_fit"]["invalid_reasons"],
                "diagnostics":{k:row["diagnostics"][k] for k in ("minimum_ess","maximum_split_rhat","maximum_tau_int")},
                "phase_mean":row["phase_mean"],"phase_error":row["phase_error"],"phase_snr":row["phase_snr"],
                "source_hash_match":source_hash_match,"shared_implementation_archive_audit":audit,
                "sample_coverage_per_saved_interval":meta["thin"]/len(a["surface_vertices"]),
                "radius_over_lattice_spacing":abs(z)*meta["surface_metadata"]["n"]/meta["surface_metadata"]["length"],
                "radius_over_box_length":abs(z)/meta["surface_metadata"]["length"]}
        if folder=="smoke":
            result["independent_observable_replay"]=independent_observable_replay(a,meta)
            report["free_tangent_control"]=free_tangent_diagnostic(a,meta)
            report["noncompact"]=noncompact_reproduction(a,summary["noncompact"])
        report["runs"].append(result)
    test_start=time.perf_counter()
    names=["test_nn_wzw_direct","test_direct_wzw_surfaces","test_direct_wzw_statistics","test_direct_wzw_experiments","test_direct_wzw_representations","test_audit_direct_wzw"]
    command=[sys.executable,"-m","unittest",*names,"-q"]
    tests=subprocess.run(command,cwd=ROOT,capture_output=True,text=True)
    import unittest
    counts={name:unittest.defaultTestLoader.loadTestsFromName(name).countTestCases() for name in names}
    def test_items(suite):
        for item in suite:
            if isinstance(item,unittest.TestSuite):
                yield from test_items(item)
            else:
                yield item
    module_scope={
        "test_nn_wzw_direct":"Matrix geometry, action identities and chosen normalization at fixed regulator; no sampled continuum Ward identity.",
        "test_direct_wzw_surfaces":"Discrete topology, intrinsic metric and finite-element operators; no uniformization, modular or sewing observable.",
        "test_direct_wzw_statistics":"Synthetic arithmetic, covariance, rejection gates and compatibility bookkeeping; no physical WZW ensemble.",
        "test_direct_wzw_experiments":"Observable bookkeeping, complex mixing gates and integration fixtures; no continuum or duality validation.",
        "test_direct_wzw_representations":"Pointwise maps, derivatives, induced Jacobian and timing; no interacting alternate-architecture ensemble equivalence.",
        "test_audit_direct_wzw":"Saved-source/array replay and corruption refusal; shared production evaluator, not independent physics validation."
    }
    inventory=[{"test_id":item.id(),"establishes_at_most":module_scope[name],
                "specific_check":item._testMethodName.removeprefix("test_").replace("_"," ")}
               for name in names for item in test_items(unittest.defaultTestLoader.loadTestsFromName(name))]
    report["old_tests"]={"status":"NUMERICALLY_SUPPORTED_IN_TESTED_REGIME" if tests.returncode==0 else "UNRESOLVED",
                         "command":"python -m unittest "+" ".join(names)+" -q","returncode":tests.returncode,
                         "runtime_seconds":time.perf_counter()-test_start,"test_counts":counts,"total":sum(counts.values()),
                         "test_inventory":inventory,
                         "stdout":tests.stdout,"stderr":tests.stderr,
                         "scope":"75 regression tests reproduced. Matrix finite differences, Haar-volume checks and Gaussian synthetic statistics include independent arithmetic. They do not test continuum WZW normalization, interacting Ward identities, or noncompact ensemble existence.",
                         "shared_assumptions":["The abelian stress test repeats the same k/4 coefficient; it does not derive its Ward normalization.","The noncompact unit test asserts the helper output is a negative quadratic without independent sampled correlators.","Basis-equivalence tests use the same finite-element field space and action.","The archive replay recomputes observations with the same DirectWZW helper and is a provenance/implementation check.","Synthetic quartic-data tests assume the quartic shape used to generate their fixture and test estimator arithmetic."]}
    report["diagnosis"]=[
      {"status":"DERIVED_UNDER_STATED_ASSUMPTIONS","claim":"A global torus TT correlator must be doubly periodic. A pure c/(2 z^4) function is not; finite-surface terms and global data cannot be omitted at r/L=.25...707."},
      {"status":"SPECIFIC_ANSATZ_FALSIFIED","claim":"All sampled separations are one or two lattice offsets, so a << r << L cannot be approached in this data. The exact finite Gaussian control already rejects the planar shape without Markov or phase errors."},
      {"status":"DERIVED_UNDER_STATED_ASSUMPTIONS","claim":"For su2_long, 16 leave-block replicas imply covariance rank at most 15 for 16 real components (smoke has only 8 replicas and rank at most 7). Increasing samples with four blocks per chain and the same chain count never removes this structural singularity. The fitted covariance inverse changes substantially on reblocking; the corresponding quoted errors are not trustworthy central-charge uncertainties."},
      {"status":"UNRESOLVED","claim":"Old TT uses a bare k/2 tr(A_z A_z). The abelian regression fixes the same convention, so neither it nor the failed fit establishes a Ward-normalized quantum stress tensor."},
      {"status":"UNRESOLVED","claim":"Log-coordinate interpolation breaks exact finite-regulator global left/right invariance. Product Haar nodes define a valid finite-dimensional chart measure for the full invertible feature map, but do not prove this particular spatial action reaches WZW."},
      {"status":"DERIVED_UNDER_STATED_ASSUMPTIONS","claim":"The n4/n8 offset lists do not compare identical physical separations. They cannot be called a continuum extrapolation."}
    ]
    # Count saved audits without silently conflating the additional smoke run.
    audited=[]
    for path in sorted((ROOT/"output"/"direct_wzw").glob("*/audit.json")):
        obj=json.loads(path.read_text()); audited.append({"folder":path.parent.name,"listed":obj.get("listed_archive_count"),"software_checks_passed":obj.get("software_checks_passed")})
    report["saved_audit_inventory"]=audited
    report["runtime_seconds"]=time.perf_counter()-start
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(encode(report),indent=2,allow_nan=False)+"\n")
    print(json.dumps(encode({"out":str(out),"runtime_seconds":report["runtime_seconds"],"fit_reproductions":[{"folder":r["folder"],"fits":r["fits"],"errors":r["independent_loop"]} for r in report["runs"]],"noncompact":report["noncompact"],"free_tangent_control":report["free_tangent_control"],"tests":report["old_tests"]["total"]}),indent=2))
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"output"/"direct_wzw_followup"/"prior_reproduction.json")
    run(parser.parse_args().output)
