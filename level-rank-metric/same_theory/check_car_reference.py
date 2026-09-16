"""Use the existing CAR loop code as an independent current-only reference."""
from pathlib import Path
import argparse,importlib.util,json,sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from freefields import Wick,physical_models

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).resolve().parents[1]/'phase2c/higher_currents/run_currents.py'
    spec=importlib.util.spec_from_file_location('existing_car_currents',source);car=importlib.util.module_from_spec(spec);spec.loader.exec_module(car)
    z=[1.6,1.05,.63,.24];patterns=[(0,0),(1,1),(2,2),(0,1,2),(0,0,2,2),(2,2,2,2),(0,1,0,1)]
    result={'source':str(source.relative_to(Path.cwd())),'rows':[]};w=Wick();models=physical_models();t=car.pauli()
    def moment(pattern,cutoff):
        n=len(pattern);value=3**(n/2)*car.current_cumulant([t[a] for a in pattern],z[:n],cutoff,channels=3)
        if n==4:
            for a,b,c,d in [(0,1,2,3),(0,2,1,3),(0,3,1,2)]:
                v1=3*car.current_cumulant([t[pattern[a]],t[pattern[b]]],[z[a],z[b]],cutoff,channels=3)
                v2=3*car.current_cumulant([t[pattern[c]],t[pattern[d]]],[z[c],z[d]],cutoff,channels=3)
                value+=v1*v2
        return value
    with progress_run('Same theory: CAR reference','CPU deterministic existing CAR loops, no higher-moment sampling campaign') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('CAR cutoff and independent free-field comparison',total=6,unit='cutoffs') as task:
            for cutoff in [4,8,16,32,64,None]:
                begin=time.perf_counter();errors=[]
                for pattern in patterns:
                    reference=moment(pattern,cutoff)
                    for name,model in models.items():
                        actual=w.moment([model['currents'][a] for a in pattern],z[:len(pattern)])
                        errors.append(abs(reference-actual)/max(1,abs(actual)))
                result['rows'].append({'cutoff':cutoff,'maximum_scaled_error':float(max(errors)),'seconds_including_wakimoto':time.perf_counter()-begin});task.advance()
        begin=time.perf_counter()
        for _ in range(200):
            for pattern in patterns:moment(pattern,None)
        result['CAR_repeated_seven_queries_seconds']=(time.perf_counter()-begin)/200
    result['relay_flush_ok']=run.flush_ok;(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
