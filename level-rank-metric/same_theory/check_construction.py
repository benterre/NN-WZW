"""Small CPU construction check; every numerical output uses free-field OPEs."""
from pathlib import Path
import argparse,json,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from freefields import *

def norm(p):return max((abs(v) for v in p.values()),default=0.)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();results={}
    with progress_run('Same WZW theory: construction','CPU recursive Wakimoto OPE verification') as run:
        results['relay_connected']=run.wait_connected(timeout=10)
        models=physical_models()
        with run.task('Direct and parent current OPEs',total=2,unit='models') as task:
            for name,model in models.items():
                w=Wick();currents=model['currents'];errors=[]
                for a in range(3):
                    for b in range(3):
                        measured=w.ope(currents[a],currents[b])
                        eps=np.zeros(3)
                        if a!=b:eps[3-a-b]=1 if (a,b) in [(0,1),(1,2),(2,0)] else -1
                        desired=add(*(scale(currents[c],1j*eps[c]) for c in range(3)))
                        errors.append(max(norm(add(measured.get(2,{}),{():-1.5} if a==b else {})),norm(add(measured.get(1,{}),scale(desired,-1))),*(norm(v) for p,v in measured.items() if p>2)))
                results[name]={'max_current_ope_error':max(errors),'current_terms':[len(p) for p in currents],'elementary_fields':model['fields'],'pair_terms':w.pair_terms}
                print(name,results[name],flush=True)
                if name=='B':
                    td=scale(add(*(w.normal(j,j) for j in model['denominator'])),1/5)
                    model['stress']=add(model['stress_parent'],scale(td,-1))
                    results[name]['coset_stress_terms']=len(model['stress'])
                    cross=[]
                    for a in currents:
                        for b in model['denominator']:cross.extend(norm(p) for p in w.ope(a,b).values())
                    results[name]['cross_ope_error']=max(cross,default=0.)
                tt=w.ope(model['stress'],model['stress']);tj=w.ope(model['stress'],currents[0])
                results[name]['TT_central']=tt.get(4,{}).get((),0).real*2
                results[name]['TT_extra']=max(norm(add(tt.get(2,{}),scale(model['stress'],-2))),norm(add(tt.get(1,{}),scale(derivative(model['stress']),-1))))
                results[name]['TJ_error']=max(norm(add(tj.get(2,{}),scale(currents[0],-1))),norm(add(tj.get(1,{}),scale(derivative(currents[0]),-1))),norm(tj.get(3,{})))
                z=(1.3+.1j,.8+.2j,.3+.05j,-.1+.1j)
                results[name]['mixed3']=[float(v) for v in (lambda v:(v.real,v.imag))(w.moment(currents,z[:3]))]
                results[name]['mixed4']=[float(v) for v in (lambda v:(v.real,v.imag))(w.moment([currents[c] for c in [0,1,0,1]],z))]
                print(name,results[name],flush=True);task.advance()
                (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    results['relay_flush_ok']=run.flush_ok;results['seconds']=time.perf_counter()-start
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
