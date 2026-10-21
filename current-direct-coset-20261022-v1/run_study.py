"""Run the scoped current-ensemble direct/coset reanalysis on CPU.

Stages checkpoint into this versioned directory; historical and heatmap data
are read-only inputs. One existing Progress Relay reporter owns each command.
"""
from __future__ import annotations
import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
from pathlib import Path
import argparse
import gc
import hashlib
import json
import math
import pickle
import shutil
import sys
import time
import numpy as np

from ensemble_adapter import (HERE, ROOT, CURRENT, models, operator, compile_gains,
    save_program, load_program, value_jacobian, engineering_factor, realify,
    geometry, sha, CachedRadialEvaluator)
from direct_wzw_progress import progress_run, configuration_presence
from continuum_checks import continuum_moment
from shared_coefficients import compile_observable
from gaussian_paths import GaussianReadoutEvaluator

HISTORY = ROOT/"level-rank-metric/same_theory"
DATA = HERE/"results"
REGULATORS = ("exponential", "smooth-ir", "symmetric")
PATTERNS = [("J1","J1"),("J2","J2"),("J3","J3"),("J1","J2"),("J1","J3"),
    ("J1","J2","J3"),("J2","J1","J3"),("J1","J1","J3","J3"),
    ("J1","J2","J1","J3"),("J3","J3","J3","J3"),("T","T"),("T","J3"),("T","J1","J1")]
POSITIONS = [(1.3+.1j,.8+.2j,.3+.05j,-.1+.1j),
    (1.55+.3j,.91-.1j,.42+.12j,-.13-.07j),
    (1.6+.15j,.61+.21j,.53+.23j,-.11+.02j),
    (1.42-.23j,.67+.08j,.18-.09j,-.12+.03j)]
FRESH = [(1.67+.22j,.83-.19j,.77-.21j,-.04+.02j),
    (1.33-.14j,.79+.24j,.36+.08j,-.11-.05j),
    (1.51+.13j,1.02-.16j,.25-.13j,.19-.12j),
    (1.28-.27j,.68+.18j,.21+.04j,-.08+.07j)]
EXCLUDED = [("J2","J3"),("J3","J1"),("J1","J3","J2"),("J3","J2","J1"),
    ("J1","J1","J1","J1"),("J1","J1","J2","J2"),("J1","J2","J2","J1"),
    ("T","J2","J2"),("T","J3","J3")]


def jwrite(path, value):
    def default(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, np.floating): return float(v)
        if isinstance(v, np.complexfloating): return [float(v.real),float(v.imag)]
        if isinstance(v, np.integer): return int(v)
        if isinstance(v, np.bool_): return bool(v)
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, complex): return [v.real, v.imag]
        raise TypeError(type(v))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=default, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def pattern_key(pattern):
    return "_".join(pattern)


def sources():
    files = [HERE/"ensemble_adapter.py", Path(__file__), ROOT/"direct_wzw_progress.py",
        CURRENT/"models.py",CURRENT/"shared_coefficients.py",CURRENT/"dag_engine.py",
        CURRENT/"gaussian_paths.py",CURRENT/"radial_cache.py",CURRENT.parent/"spectral.py"]
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def freeze():
    path=HERE/"protocol.json"
    if path.exists():
        protocol=json.loads(path.read_text())
        for p,h in protocol["current_numerical_source_hashes"].items():
            if sha(ROOT/p)!=h:
                raise ValueError("Frozen CURRENT numerical source changed: "+p)
        if not (HERE/"disk_pairs.npz").exists():
            from figure_studio.tt_biphase import configuration
            grids=configuration()[1]
            np.savez_compressed(HERE/"disk_pairs.npz",primary=grids["disk_primary"],validation=grids["disk_validation"])
        return protocol
    DATA.mkdir(exist_ok=True)
    epssource=CURRENT/"tt_gaussian_relative_optimum_20261020/results.json"
    epsraw=json.loads(epssource.read_text())
    eps={r:float(epsraw[r]["epsilon_B"]) for r in REGULATORS}
    from figure_studio.tt_biphase import configuration
    grids=configuration()[1]
    np.savez_compressed(HERE/"disk_pairs.npz",primary=grids["disk_primary"],validation=grids["disk_validation"])
    ttpoints={}
    for ri,r in enumerate(REGULATORS,1):
        ttpoints[r]={}
        for name in ("W","C"):
            path2=CURRENT/f"tt_manuscript_heatmaps_20261021_v1/tt_{name}_R{ri}_data.npz"
            with np.load(path2) as bank:
                ttpoints[r][name]={}
                for L in (256,4096):
                    ix=np.where(bank["L"]==L)[0]
                    if len(ix)!=1:raise ValueError("Missing exact TT width")
                    j=int(ix[0]);mask=bank["near_optimal_mask"][:,j]
                    ttpoints[r][name][str(L)]=dict(alpha=float(bank["alpha_star"][j]),
                        near_5percent_alpha=bank["alpha"][mask].tolist(),error=float(bank["minimum_error"][j]),
                        source=str(path2.relative_to(ROOT)),sha256=sha(path2),
                        status="imported compatible TT selection, not reoptimized")
    alpha_centres=sorted({0.,.5,1.}|{z["alpha"] for r in ttpoints.values() for m in r.values() for z in m.values()})
    alpha_nodes=sorted({float(a+h) for a in alpha_centres for h in (-.002,-.001,0.,.001,.002)})
    starts={}
    for name,p in (("W",2),("C",20)):
        rng=np.random.default_rng(2026102201+(name=="C"))
        directions=rng.normal(size=(3,p));directions/=np.linalg.norm(directions,axis=1)[:,None]
        starts[name]=directions.tolist()
    ci=[i for i in range(52) if i%4==0 and i//4 not in (1,6,8)]
    train_complex=sorted(set(ci)|{i for i in range(52) if i%4==1 and i//4 not in (1,6,8)})
    held_complex=[i for i in range(52) if i not in train_complex]
    numerical={str(p.relative_to(ROOT)):sha(p) for p in [
        CURRENT/"models.py",CURRENT/"shared_coefficients.py",CURRENT/"dag_engine.py",
        CURRENT/"gaussian_paths.py",CURRENT/"radial_cache.py",CURRENT.parent/"spectral.py"]}
    protocol=dict(version=1,date="2026-10-22",presentations={"W":"SU(2)_3","C":"SU(6)_1/SU(3)_2"},
        width_symbol="L",parameter_count={"W":2,"C":20},scalar_ghost_amplitudes_per_L={"W":3,"C":35},
        law="shared frequencies and scalar phases; species-specific independent Gaussian amplitudes; draft asymmetric ghost convention",
        normalizers="C_phi=2sqrt(Z)/sigma, C_beta=-i sqrt(Z)/sigma,C_gamma=sqrt(Z)/sigma; radial Z notation only",
        momentum_bounds=[.01,1000.],epsilons=eps,epsilon_source=str(epssource.relative_to(ROOT)),
        epsilon_source_sha256=sha(epssource),fixed_epsilon=True,regulators=list(REGULATORS),
        widths=[256,4096],alpha_baseline=[0.,.5,1.],alpha_centres=alpha_centres,alpha_nodes=alpha_nodes,
        alpha_difference_steps=[.002,.001],tt_optimal_imports=ttpoints,
        patterns=PATTERNS,positions=POSITIONS,fresh_positions=FRESH,excluded_patterns=EXCLUDED,
        coordinate_order="pattern major, then positions; all real followed by all imaginary",
        Omega="I/104 after documented engineering factors; separate TT metric",
        factors=[[engineering_factor(p,z) for z in POSITIONS] for p in PATTERNS],
        train_complex=train_complex,held_complex=held_complex,
        train_real=train_complex+[i+52 for i in train_complex],
        held_real=held_complex+[i+52 for i in held_complex],
        split_policy="no excluded pattern in discovery or calibration; fresh positions and nine excluded components never fitted",
        quadrature_orders=[24,40],refinement_order=56,finite_difference_theta_steps=[2e-4,1e-4],
        rank_floor=1e-9,relative_rank_tolerance=1e-9,derivative_error_multiplier=10,
        nearby_theta_amplitudes=[.002,.01],frozen_unit_directions=starts,
        theta_bound=.3,penalty=1e-6,iterations=24,physical_step_cap=.02,
        optimizer="bounded local quadratic least squares, actual-loss acceptance; loss=0.5 RMS^2",
        local_gradient_steps=40,local_amplitudes=[.01,.001,.0001],
        coordinate_S="diag(geomspace(.2,5,p)); bounds/penalty/physical step cap transported",
        sampling=dict(position=[1.3+.1j,.3+.05j],se_gate=.03,total_error_gate=.1,
            total_error_margin=1.96,pilot_samples=256,production_repeats=4,
            samples_per_repeat=1024,max_total_samples=4096,batch=16,seeds=[2026102231,2026102232,2026102233,2026102234],
            raw_scope="literal complete independent networks, selected Cartan product",
            conditional_scope="Gaussian amplitudes integrated; shared frequencies/phases retained",
            residual_scope="current deterministic finite radial integrals, not network-law samples"),
        timing=dict(repeats=3,thread_count=1,warmup_calls=3,bank_calls=1000,jacobian_calls=200,
            operating_point=["symmetric",256,0.],startup_separate=True,
            gate_relative_bank=.01,gate_TJJ=.01,other_heatmap_processes_must_be_idle=True),
        exclusions=["other ranks","charged sewing","O9 compression","semantic transfer","depth"],
        current_numerical_source_hashes=numerical,initial_driver_source_hashes=sources())
    protocol["protocol_sha256"]=hashlib.sha256(json.dumps(protocol,sort_keys=True,default=lambda x:[x.real,x.imag] if isinstance(x,complex) else x).encode()).hexdigest()
    jwrite(HERE/"protocol.json",protocol)
    snapshot=HERE/"source_initial";snapshot.mkdir()
    for f in (HERE/"ensemble_adapter.py",Path(__file__)):shutil.copyfile(f,snapshot/f.name)
    return json.loads((HERE/"protocol.json").read_text())


def stage_prepare(protocol, reporter, smoke=False):
    out=DATA/("prepare_smoke" if smoke else "compiled");out.mkdir(exist_ok=True)
    pairs=[(name,p) for name in ("W","C") for p in dict.fromkeys(PATTERNS+EXCLUDED)]
    omitted=[("C",p) for p in EXCLUDED[4:7]]
    pairs=[pair for pair in pairs if pair not in omitted]
    jwrite(out/"unresolved_components.json",dict(omitted=omitted,
        reason="bounded exact compilation exceeded resources; these excluded-component checks have no claimed result"))
    if smoke:pairs=[("W",("J3","J3")),("C",("T","T"))]
    manifest=[]
    all_models=models()
    with reporter.task("Compile current readouts with covariance gains",total=len(pairs),unit="patterns") as task:
        for name,pattern in pairs:
            path=out/f"{name}_{pattern_key(pattern)}.pkl"
            begin=time.perf_counter()
            if path.exists():
                program=load_program(path);origin="structural checkpoint"
            else:
                program=compile_gains(all_models[name],pattern)
                canonical=compile_observable([operator(all_models[name],p) for p in pattern],all_models[name]["lambdas"],
                    sharing="shared",ghost_convention="draft",scalar_phases="shared")
                if program.observable.expression!=canonical.expression:
                    raise AssertionError("Gain-zero expression differs from CURRENT compiler")
                save_program(program,path);origin="fresh current compilation"
            row=dict(name=name,pattern=pattern,origin=origin,seconds=time.perf_counter()-begin,
                     pickle_bytes=path.stat().st_size,sha256=sha(path),**program.metadata)
            manifest.append(row)
            jwrite(out/"manifest.json",manifest)
            print(json.dumps({k:row[k] for k in ("name","pattern","seconds","tagged_terms","canonical_groups","gain_signatures","nodes")}),flush=True)
            del program;gc.collect();task.advance()
    return {"compiled_patterns":len(manifest),"manifest":str(out/"manifest.json")}


def load_models_programs(bank="historical"):
    patterns=EXCLUDED if bank=="excluded" else PATTERNS
    return {(name,pattern):load_program(DATA/"compiled"/f"{name}_{pattern_key(pattern)}.pkl")
            for name in ("W","C") for pattern in patterns}


def stage_integrate(protocol,reporter,bank="historical",smoke=False):
    out=DATA/("integrate_smoke" if smoke else "integrals")/bank;out.mkdir(parents=True,exist_ok=True)
    patterns=EXCLUDED if bank=="excluded" else PATTERNS
    positions=FRESH if bank in ("fresh","excluded") else POSITIONS
    regs=REGULATORS
    alphas=np.array(protocol["alpha_nodes"] if bank=="historical" else protocol["alpha_centres"])
    if smoke:
        patterns=[("J3","J3")];positions=POSITIONS[:1];regs=("symmetric",);alphas=np.array([0.,.5,1.])
    all_models=models()
    total=len(patterns)*len(positions)*len(regs)
    summary=[]
    with reporter.task("Current finite population integrals: "+bank,total=total,unit="configurations") as task:
        for regulator in regs:
            for pi,pattern in enumerate(patterns):
                programs={}
                for name in ("W","C"):
                    preferred=DATA/"compiled_pairs_v1"/f"{name}_{pattern_key(pattern)}.pkl"
                    original=DATA/"compiled"/f"{name}_{pattern_key(pattern)}.pkl"
                    programs[name]=load_program(preferred if preferred.exists() else original)
                for zi,z in enumerate(positions):
                    path=out/f"{regulator}_{pi:02d}_g{zi}.npz"
                    if path.exists():task.advance();continue
                    begin=time.perf_counter(); arrays={"alpha":alphas,"positions":np.asarray(z[:len(pattern)])}
                    details=[]
                    for order in protocol["quadrature_orders"]:
                        evaluator=CachedRadialEvaluator(alphas,z[:len(pattern)],ir=.01,uv=1000.,
                            epsilon=protocol["epsilons"][regulator],regulator=regulator,order=order,
                            max_cache_bytes=64*1024**2)
                        for name,program in programs.items():
                            parts,ind,diag=program.integrate(evaluator)
                            arrays[f"{name}_q{order}"]=parts
                            arrays[f"{name}_indicator_q{order}"]=ind
                            details.append(dict(name=name,order=order,graph_seconds=diag["seconds"],
                                graph_peak_bytes=diag["numeric_peak_live_bytes"],radials=diag["radial_integrals"]))
                        del evaluator;gc.collect()
                    for name,program in programs.items():
                        arrays[name+"_continuum"]=program.holomorphic_components(z[:len(pattern)])
                        reference=continuum_moment(all_models[name],pattern,z[:len(pattern)])
                        observed=arrays[name+"_continuum"].sum()
                        if abs(observed-reference)>1e-8*max(1,abs(reference)):
                            raise AssertionError(("Continuum current regression",name,pattern,observed,reference))
                        arrays[name+"_reference"]=np.asarray(reference)
                    np.savez_compressed(path,**arrays)
                    summary.append(dict(file=path.name,seconds=time.perf_counter()-begin,details=details))
                    jwrite(out/"integration_records.json",summary)
                    print(json.dumps({"bank":bank,"regulator":regulator,"pattern":pattern,"g":zi,"seconds":summary[-1]["seconds"]}),flush=True)
                    task.advance()
                del programs;gc.collect()
    return {"bank":bank,"new_configurations":len(summary)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["freeze","prepare","integrate","smoke"])
    parser.add_argument("--bank",choices=["historical","fresh","excluded"],default="historical")
    parser.add_argument("--require-relay",action="store_true")
    args=parser.parse_args();protocol=freeze()
    start=time.perf_counter()
    starting_sources=sources()
    snapshots=HERE/"stage_sources";snapshots.mkdir(exist_ok=True)
    snapshot=snapshots/f"{args.stage}_{args.bank}_{sha(__file__)[:12]}.py"
    if not snapshot.exists():shutil.copyfile(__file__,snapshot)
    with progress_run("Current W/C reanalysis: "+args.stage,
        "CPU current shared-frequency ensemble; separate frozen study",require_connected=args.require_relay,
        close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        if args.stage=="prepare":result=stage_prepare(protocol,reporter)
        elif args.stage=="integrate":result=stage_integrate(protocol,reporter,args.bank)
        elif args.stage=="smoke":
            # Execute the actual gain adapter on a small safe finite workload.
            stage_prepare(protocol,reporter,smoke=True)
            p=compile_gains(models()["W"],("J3","J3"))
            ev=CachedRadialEvaluator([0.,.5,1.],POSITIONS[0][:2],ir=.01,uv=1000.,
                epsilon=protocol["epsilons"]["symmetric"],regulator="symmetric",order=24,max_cache_bytes=16*1024**2)
            c,ind,diag=p.integrate(ev);v,j=value_jacobian(p,c,np.zeros(2),256)
            result={"mean_real":v.real.tolist(),"mean_imag":v.imag.tolist(),"jacobian_norm":float(np.linalg.norm(j)),
                    "finite_degree_count":p.degree_count,"configuration_presence":configuration_presence()}
        else:result={"protocol_sha256":protocol["protocol_sha256"]}
    record=dict(stage=args.stage,bank=args.bank,seconds=time.perf_counter()-start,
        relay_connected=connected,relay_flush_ok=reporter.flush_ok,shutdown_bound_seconds=5,
        stage_source_hashes=starting_sources,ending_source_hashes=sources(),
        source_changed_during_run=bool(starting_sources!=sources()),result=result)
    jwrite(DATA/f"last_{args.stage}_{args.bank}.json",record)
    print(json.dumps(record,default=str),flush=True)


if __name__=="__main__":main()
