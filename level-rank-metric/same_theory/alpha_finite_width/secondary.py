"""Ward changes and bounded two-sector resource allocation, after the main maps."""
import argparse,json,pickle,sys
from pathlib import Path
import numpy as np
from coefficients import *
from alpha_law import Law
from run_maps import FRESH
from freefields import derivative
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def pad(c):return np.pad(c,((0,0),(0,8-c.shape[1])))


def remap(expr,indices):
    return {tuple(tuple(sorted((k,d,indices[p]) for k,d,p in pool)) for pool in pools):c for pools,c in expr.items()}


def ward(model,alphas,z):
    e=Engine(Law(),alphas,z,28);j=model['currents'];t=model['stress'];cache={}
    def C(ops,indices):
        key=tuple(tuple(op.items()) for op in ops)
        if key not in cache:cache[key]=compile_expression(ops)[0]
        return pad(e.expression(remap(cache[key],indices))[0])
    current=C([j[0],j[1],j[2]],[0,1,2])-1j*(C([j[2],j[2]],[1,2])/(z[0]-z[1])-C([j[1],j[1]],[2,1])/(z[0]-z[2]))
    current*=probe_scale((0,1,2),z[:3])
    pair=C([j[0],j[0]],[1,2]);dz1=C([derivative(j[0]),j[0]],[1,2]);dz2=C([j[0],derivative(j[0])],[1,2])
    stress=C([t,j[0],j[0]],[0,1,2])-(1/(z[0]-z[1])**2+1/(z[0]-z[2])**2)*pair-dz1/(z[0]-z[1])-dz2/(z[0]-z[2])
    stress*=probe_scale(('T',0,0),z[:3])
    return np.stack([current,stress],axis=1)


def allocate(model,expressions,positions,alphas=(0.,.5,1.05),budget=None):
    s_count=sum(f[0]=='s' for f in model['fields']);g_count=len(model['fields'])-s_count
    budget=256*(s_count+g_count) if budget is None else budget
    settings=[(a,b,f) for a in range(3) for b in range(3) for f in [.1,.25,.5,.75,.9]]
    output=[]
    for z in positions:
        e=Engine(Law(),alphas,z,28)
        # Cache all finite species polynomials once before allocation.
        for expr in expressions.values():
            for pools in expr:
                for pool in pools:e.moment(pool)
        rows=[]
        for ai,bi,fraction in settings:
            ms=max(1,int(budget*fraction/s_count));mg=max(1,int((budget-s_count*ms)/g_count));values=[]
            for pat in PATTERNS:
                total=0j;baseline=0j
                for pools,c in expressions[pat].items():
                    value=c;limit=c
                    for pool in pools:
                        scalar=pool[0][0]=='s';a=ai if scalar else bi;m=ms if scalar else mg
                        poly=e.moment(pool)[a];value*=poly@((1/m)**np.arange(len(poly)));limit*=poly[0]
                    total+=value;baseline+=limit
                values.append((total-baseline)*probe_scale(pat,z[:len(pat)]))
            rows.append(values)
        output.append(rows)
    data=np.transpose(output,(1,2,0))
    details=[{'alpha_scalar':alphas[a],'alpha_ghost':alphas[b],'scalar_width':max(1,int(budget*f/s_count)),
              'ghost_width':max(1,int((budget-s_count*max(1,int(budget*f/s_count)))/g_count)),
              'budget':budget} for a,b,f in settings]
    return data,details


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--maps',required=True);args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);models=models_with_stress()
    with (Path(args.maps)/'expressions.pkl').open('rb') as f:expressions=pickle.load(f)
    alphas=np.round(np.linspace(-2,2,81),12);arrays={'alphas':alphas};result={}
    with progress_run('WZW alpha Ward and resources','Finite Ward changes and bounded scalar/ghost allocation on CPU') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for name,model in models.items():
            with run.task(f'{name} Ward configurations',total=3,unit='configurations') as task:
                arrays[name+'_ward']=np.array([ward(model,alphas,z) for z in [POSITIONS[0],FRESH[0],FRESH[1]]]);task.advance(3)
            with run.task(f'{name} sector allocations',total=2,unit='banks') as task:
                x,details=allocate(model,expressions[name],POSITIONS);task.advance()
                y,_=allocate(model,expressions[name],FRESH);task.advance()
            arrays[name+'_allocation_discovery']=x;arrays[name+'_allocation_fresh']=y
            error=np.sqrt(np.sum(abs(x)**2,axis=(1,2))/104);held=np.sqrt(np.sum(abs(y)**2,axis=(1,2))/104)
            i=int(np.argmin(error));result[name]={'allocations':details,'discovery_errors':error.tolist(),'fresh_errors':held.tolist(),
                                               'selected_index':i,'selected':details[i],'selected_discovery':float(error[i]),'selected_fresh':float(held[i])}
            np.savez_compressed(out/'arrays.npz',**arrays)
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
