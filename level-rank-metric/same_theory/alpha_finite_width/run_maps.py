"""CPU coefficient tables, frozen physical objectives and width/alpha maps."""
import argparse, hashlib, json, pickle, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from direct_wzw_progress import progress_run
from alpha_law import Law
from coefficients import *

HERE=Path(__file__).resolve().parent
FRESH=[(1.17+.21j,.73-.13j,.27+.08j,-.18-.11j),
       (.97+.17j,.16-.08j,-.29+.12j,-.62-.09j),
       tuple(z+.37-.22j for z in POSITIONS[0]),
       tuple(z*np.exp(.43j) for z in POSITIONS[1])]
EXTRA=[(0,2,1),(1,1,2,2),('T',1,1)]


def pad(c,size=8):return np.pad(c,((0,0),(0,size-c.shape[1])))


def bank(model,expressions,law,alphas,positions,patterns,order,run):
    results=[];bounds=[];start=time.perf_counter()
    ops={**dict(enumerate(model['currents'])),'T':model['stress']}
    with run.task('Finite coefficient integrals',total=len(positions),unit='configurations') as task:
        for z in positions:
            e=Engine(law,alphas,z,order);rows=[];absolute=[]
            for pattern in patterns:
                c,b=e.expression(expressions[pattern]);s=probe_scale(pattern,z[:len(pattern)])
                rows.append(pad(c)*s);absolute.append(pad(b)*abs(s))
            # Connected current four-point functions include finite lower moments.
            for pattern in [(0,0,2,2),(2,2,2,2)]:
                c,b=e.expression(expressions[pattern]);c=pad(c);b=pad(b)
                for pairing in [((0,1),(2,3)),((0,2),(1,3)),((0,3),(1,2))]:
                    products=[]
                    for i,j in pairing:
                        expr,_=compile_expression([ops[pattern[i]],ops[pattern[j]]])
                        remap={tuple(tuple((k,d,i if p==0 else j) for k,d,p in pool) for pool in pools):v for pools,v in expr.items()}
                        products.append(e.expression(remap)[0])
                    c-=pad(e.polymul(*products))
                rows.append(c*probe_scale(pattern,z));absolute.append(b*abs(probe_scale(pattern,z)))
            results.append(rows);bounds.append(absolute);task.advance()
    # axes alpha, pattern, configuration, inverse-width power
    return np.transpose(results,(2,1,0,3)),np.transpose(bounds,(2,1,0,3)),time.perf_counter()-start


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--smoke',action='store_true');ap.add_argument('--order',type=int,default=20)
    ap.add_argument('--alpha-step',type=float,default=.05);ap.add_argument('--symbolic');args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    raw=(HERE/'protocol.json').read_bytes();(out/'protocol.json').write_bytes(raw)
    alphas=np.array([-.5,0,.5]) if args.smoke else np.round(np.arange(-2,2+args.alpha_step/2,args.alpha_step),12)
    result={'protocol_sha256':hashlib.sha256(raw).hexdigest(),'order':args.order,'smoke':args.smoke,'timings':{},'compilation':{}}
    models=models_with_stress();expressions={};arrays={'alphas':alphas,'widths':2.**np.arange(0,17)}
    with progress_run('WZW alpha coefficients','Exact finite feature partitions; CPU finite radial integrals') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for name,model in models.items():
            ops={**dict(enumerate(model['currents'])),'T':model['stress']};expressions[name]={};details=[]
            with run.task(f'{name} physical polynomials',total=len(PATTERNS+EXTRA),unit='patterns') as task:
                for pat in PATTERNS+EXTRA:
                    expr,count=compile_expression([ops[p] for p in pat]);expressions[name][pat]=expr
                    details.append({'pattern':pat,'compatible_operator_terms':count,'species_moment_products':len(expr)})
                    task.advance()
            result['compilation'][name]=details
        if args.symbolic:
            with Path(args.symbolic).open('rb') as f:radial=pickle.load(f)
            expressions={name:{pat:{'__radial__':recipe} for pat,recipe in bank.items()} for name,bank in radial.items()}
            result['symbolic_recipes']=args.symbolic
        with (out/'expressions.pkl').open('wb') as f:pickle.dump(expressions,f)
        settings=protocol['regulators'][:1] if args.smoke else protocol['regulators']
        for setting in settings:
            law=Law(**setting['law'])
            for name,model in models.items():
                positions=POSITIONS[:1] if args.smoke else POSITIONS
                c,b,seconds=bank(model,expressions[name],law,alphas,positions,PATTERNS,args.order,run)
                arrays[f"{setting['name']}_{name}"]=c;arrays[f"{setting['name']}_{name}_absolute"]=b
                result['timings'][f"{setting['name']}_{name}"]=seconds
                np.savez_compressed(out/'coefficients.npz',**arrays)
                print(setting['name'],name,'seconds',seconds,'max coefficient',abs(c).max(),flush=True)
                if not args.smoke:
                    c,b,seconds=bank(model,expressions[name],law,alphas,FRESH,PATTERNS+EXTRA,args.order,run)
                    arrays[f"{setting['name']}_{name}_fresh"]=c;arrays[f"{setting['name']}_{name}_fresh_absolute"]=b
                    result['timings'][f"{setting['name']}_{name}_fresh"]=seconds
                    np.savez_compressed(out/'coefficients.npz',**arrays)
        result['relay_snapshot']=run.snapshot()
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
