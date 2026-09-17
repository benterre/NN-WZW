"""Build and check the common CPU physical-probe programs."""
from pathlib import Path
import argparse,json,pickle,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from freefields import *
from diagrams import *

def models_with_stress():
    models=physical_models();w=Wick();b=models['B']
    b['stress']=add(b['stress_parent'],scale(add(*(w.normal(j,j) for j in b['denominator'])),-.2))
    return models

PATTERNS=[(0,0),(1,1),(2,2),(0,1),(0,2),(0,1,2),(1,0,2),(0,0,2,2),(0,1,0,2),(2,2,2,2),('T','T'),('T',2),('T',0,0)]
POSITIONS=[(1.3+.1j,.8+.2j,.3+.05j,-.1+.1j),
           (1.55+.3j,.91-.1j,.42+.12j,-.13-.07j),
           (1.6+.15j,.61+.21j,.53+.23j,-.11+.02j),
           (1.42-.23j,.67+.08j,.18-.09j,-.12+.03j)]

def build(model,run):
    ops={i:p for i,p in enumerate(model['currents'])};ops['T']=model['stress']
    programs=[];details=[];w=Wick()
    with run.task('Compile actual current Wick contractions',total=len(PATTERNS),unit='patterns') as task:
        for pattern in PATTERNS:
            begin=time.perf_counter();diagrams,stats=compile_diagrams([ops[p] for p in pattern])
            compile_seconds=time.perf_counter()-begin
            for z in POSITIONS:
                prog=Program(diagrams,z[:len(pattern)],model['fields'])
                exact=w.moment([ops[p] for p in pattern],z[:len(pattern)])
                if abs(prog.evaluate()-exact)>2e-8*max(1,abs(exact)):
                    raise AssertionError((pattern,prog.evaluate(),exact))
                programs.append(prog)
            stats.update(pattern=pattern,seconds=time.perf_counter()-begin,compile_seconds=compile_seconds,validation_seconds=time.perf_counter()-begin-compile_seconds)
            details.append(stats);print(stats,flush=True);task.advance()
    return programs,details

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);results={};programs={}
    with progress_run('Same theory: physical probes','CPU literal Wick diagrams with no affine shortcut') as run:
        results['relay_connected']=run.wait_connected(timeout=10)
        models=models_with_stress()
        for name,model in models.items():
            programs[name],results[name]=build(model,run)
            with (out/f'{name}_programs.pkl').open('wb') as f:pickle.dump(programs[name],f)
            (out/'compilation.json').write_text(json.dumps(results,indent=2)+'\n')
    results['relay_flush_ok']=run.flush_ok
    (out/'compilation.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
