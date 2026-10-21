"""Frozen excluded components at fresh positions; no fitting on this bank."""
import os
for _k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[_k]="1"
import argparse
import json
import time
import zipfile
import gc
import numpy as np
from ensemble_adapter import (models,compile_gains,load_program,save_program,
    CachedRadialEvaluator,value_jacobian,engineering_factor,realify,sha)
from pair_gain_adapter import pair_program
from run_study import freeze,jwrite,DATA,REGULATORS,EXCLUDED,FRESH,pattern_key
from direct_wzw_progress import progress_run

SELECTED=[0,1,2,3,7,8]


def integrate(p,reporter,out):
    # Three dense coset quartics exceeded bounded exact-compiler resources.
    # The same patterns remain excluded, rather than being mislabeled passed.
    jwrite(out/"stage_protocol.json",dict(protocol_sha256=p["protocol_sha256"],source_sha256=sha(__file__),
        selected_pattern_indices=SELECTED,positions=FRESH,alpha=0.,widths=[256,4096],
        omitted_pattern_indices=[4,5,6],omission="bounded exact compilation not resolved; no numerical result claimed",
        metric="original engineering factors; equal real-coordinate weights on this explicitly smaller bank",
        no_fit_or_tuning=True,reference="independent canonical holomorphic contractions"))
    programs={};model=models()
    for n in ("W","C"):
        for pi in SELECTED:
            pat=EXCLUDED[pi];path=DATA/"compiled_pairs_v1"/f"{n}_{pattern_key(pat)}.pkl"
            if not path.exists():
                base=DATA/"compiled"/f"{n}_{pattern_key(pat)}.pkl"
                prog=load_program(base) if base.exists() else compile_gains(model[n],pat)
                if not base.exists():save_program(prog,base)
                save_program(pair_program(prog),path)
            programs[n,pi]=load_program(path)
    with reporter.task("Excluded component integrals",total=72,unit="configurations") as task:
        for r in REGULATORS:
            for pi in SELECTED:
                pat=EXCLUDED[pi]
                for zi,z in enumerate(FRESH):
                    path=out/f"{r}_{pi:02d}_g{zi}.npz"
                    if path.exists():task.advance();continue
                    arrays={"factor":engineering_factor(pat,z)}
                    for order in (24,40):
                        ev=CachedRadialEvaluator([0.],z[:len(pat)],ir=.01,uv=1000.,
                            epsilon=p["epsilons"][r],regulator=r,order=order,max_cache_bytes=32*1024**2)
                        for n in ("W","C"):
                            prog=programs[n,pi];c,ind,diag=prog.integrate(ev)
                            arrays[f"{n}_q{order}"]=c[:,:,0];arrays[n+"_exponents"]=prog.exponents
                            arrays[n+"_reference"]=prog.holomorphic_components(z[:len(pat)]).sum()
                        del ev;gc.collect()
                    np.savez_compressed(path,**arrays);task.advance()
    with reporter.task("Additional direct dense excluded quartics: R3",total=12,unit="configurations") as task:
        for pi in (4,5,6):
            prog=load_program(DATA/"compiled_pairs_v1"/f"W_{pattern_key(EXCLUDED[pi])}.pkl")
            for r in ("symmetric",):
                for zi,z in enumerate(FRESH):
                    path=out/f"W_only_{r}_{pi:02d}_g{zi}.npz"
                    if path.exists():task.advance();continue
                    arrays={"factor":engineering_factor(EXCLUDED[pi],z),"exponents":prog.exponents,
                        "reference":prog.holomorphic_components(z).sum()}
                    for order in (24,40):
                        ev=CachedRadialEvaluator([0.],z,ir=.01,uv=1000.,epsilon=p['epsilons'][r],
                            regulator=r,order=order,max_cache_bytes=32*1024**2)
                        arrays[f"q{order}"]=prog.integrate(ev)[0][:,:,0]
                        del ev;gc.collect()
                    np.savez_compressed(path,**arrays);task.advance()


def evaluate(p,reporter,out):
    # A dependent stage may be queued while the independent R3 direct-only
    # integrations are still running. Count only successfully closed archives.
    expected=[out/f'W_only_symmetric_{pi:02d}_g{zi}.npz' for pi in (4,5,6) for zi in range(4)]
    deadline=time.monotonic()+1800;previous=0
    with reporter.task('Await completed R3 direct excluded inputs',total=12,unit='files') as waiting:
        while previous<12:
            ready=0
            for path in expected:
                try:
                    with np.load(path) as d:
                        if 'q40' in d and 'reference' in d:ready+=1
                except (OSError,ValueError,EOFError,zipfile.BadZipFile):pass
            if ready>previous:waiting.advance(ready-previous);previous=ready
            if previous==12:break
            if time.monotonic()>deadline:raise TimeoutError('R3 direct excluded archives incomplete; rerun integrate before evaluate')
            time.sleep(2)
    fits=json.loads((DATA/"calibration/fits.json").read_text());rows=[];arrays={}
    with reporter.task("Untuned excluded checks",total=len(fits),unit="fits") as task:
        for fit in fits:
            n,r,L=fit["name"],fit["regulator"],fit["L"]
            result={};vectors={}
            for label,theta in (("canonical",np.zeros(len(fit["theta"]))),("calibrated",np.array(fit["theta"]))):
                values=[];refs=[];low=[];components=[]
                for pi in SELECTED:
                    v=[];ref=[];lo=[]
                    for zi in range(4):
                        with np.load(out/f"{r}_{pi:02d}_g{zi}.npz") as d:
                            gains=np.exp(d[n+"_exponents"]@theta);factor=complex(d["factor"])
                            v.append((gains@np.polynomial.polynomial.polyval(1/L,d[n+"_q40"].T))*factor)
                            lo.append((gains@np.polynomial.polynomial.polyval(1/L,d[n+"_q24"].T))*factor)
                            ref.append(complex(d[n+"_reference"])*factor)
                    values.extend(v);refs.extend(ref);low.extend(lo)
                    components.append(dict(pattern=EXCLUDED[pi],absolute_complex_RMS=float(np.linalg.norm(np.array(v)-ref)/2)))
                y=realify(np.array(values));reference=realify(np.array(refs))
                result[label]=dict(RMS=float(np.linalg.norm(y-reference)/np.sqrt(len(y))),
                    order_change_RMS=float(np.linalg.norm(np.array(values)-low)/np.sqrt(2*len(values))),components=components)
                vectors[label]=y
            key=f"{n}_{r}_L{L}_start{fit['start']}"
            arrays[key+"_canonical"]=vectors["canonical"];arrays[key+"_calibrated"]=vectors["calibrated"]
            arrays[key+"_reference"]=reference
            rows.append(dict(name=n,regulator=r,L=L,start=fit["start"],**result));task.advance()
    jwrite(out/"results.json",rows);np.savez_compressed(out/"arrays.npz",**arrays)
    direct=[]
    for fit in fits:
        if fit['name']!='W' or fit['regulator']!='symmetric':continue
        r,L=fit['regulator'],fit['L'];entry=dict(name='W',regulator=r,L=L,start=fit['start'])
        for label,theta in [('canonical',np.zeros(2)),('calibrated',np.array(fit['theta']))]:
            errs=[];patterns=[]
            for pi in (4,5,6):
                values=[];reference=[]
                for zi in range(4):
                    with np.load(out/f'W_only_{r}_{pi:02d}_g{zi}.npz') as d:
                        gain=np.exp(d['exponents']@theta)
                        values.append(complex(d['factor'])*(gain@np.polynomial.polynomial.polyval(1/L,d['q40'].T)))
                        reference.append(complex(d['factor'])*complex(d['reference']))
                error=np.array(values)-reference;errs.extend(error)
                patterns.append(dict(pattern=EXCLUDED[pi],absolute_complex_RMS=float(np.linalg.norm(error)/2)))
                arrays[f'W_{r}_L{L}_start{fit["start"]}_{label}_dense{pi}']=np.array(values)
            common=next(x for x in rows if x['name']=='W' and x['regulator']==r and x['L']==L and x['start']==fit['start'])[label]['RMS']
            extra_real_RMS=float(np.linalg.norm(errs)/np.sqrt(24))
            entry[label]=dict(three_dense_patterns=patterns,dense_real_RMS=extra_real_RMS,
                all_nine_patterns_real_RMS=float(np.sqrt((48*common**2+24*extra_real_RMS**2)/72)))
        direct.append(entry)
    jwrite(out/'W_full_nine_results.json',direct);np.savez_compressed(out/'arrays.npz',**arrays)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["integrate","evaluate"]);args=parser.parse_args()
    p=freeze();out=DATA/"excluded";out.mkdir(exist_ok=True);begin=time.perf_counter()
    with progress_run("Current W/C: "+args.stage+" excluded components",
        "Disjoint components and genuinely fresh positions; unresolved dense quartics declared",close_timeout=5) as reporter:
        connected=reporter.wait_connected(timeout=10)
        if args.stage=="integrate":integrate(p,reporter,out)
        else:evaluate(p,reporter,out)
    jwrite(out/f"{args.stage}_lifecycle.json",dict(seconds=time.perf_counter()-begin,relay_connected=connected,relay_flush_ok=reporter.flush_ok))


if __name__=="__main__":main()
