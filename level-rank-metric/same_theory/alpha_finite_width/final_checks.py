"""Independent differentiated integrals and final numerical consistency checks."""
import argparse, hashlib, json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import jv
from alpha_law import Law
from coefficients import Engine, PATTERNS, POSITIONS, probe_scale
from physical import PhysicalModel
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def differentiated_recipe(engine, recipe, alpha):
    """Differentiate finite integrals, including L_alpha, before multiplication."""
    law=engine.law
    meanlog=quad(lambda p: np.log(p/law.p0)*np.exp(2*alpha*np.log(p/law.p0)-law.eps*p-law.logL(alpha))/p,
                 law.ir,law.uv,epsabs=1e-11,epsrel=1e-12)[0]
    derivatives={}
    def radial_derivative(r,n,wave):
        key=(r,n,wave)
        if key not in derivatives:
            z=sum(s*x for s,x in zip(wave,engine.positions))
            b=jv(n,2*engine.p*abs(z))*np.exp(-1j*n*np.angle(z))
            weight=np.exp((r-1)*law.logL(alpha)-2*(r-1)*alpha*engine.logs)*engine.w*engine.p**n
            derivatives[key]=np.sum(weight*b*2*(r-1)*(meanlog-engine.logs))
        return derivatives[key]
    size=1+max((j for j,factors in recipe),default=0)
    value=np.zeros(size,complex);derivative=np.zeros(size,complex)
    for (j,factors),coefficient in recipe.items():
        c=float(coefficient[0])+1j*float(coefficient[1])
        values=[engine.radial(*f)[0] for f in factors]
        value[j]+=c*np.prod(values)
        for i,f in enumerate(factors):
            derivative[j]+=c*radial_derivative(*f)*np.prod(values[:i]+values[i+1:])
    return value,derivative


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args()
    here=Path(__file__).resolve().parent;out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    read=lambda p:json.loads((here/p).read_text(encoding='utf-8'))
    with (here/'results/exact_readout/radial_recipes.pkl').open('rb') as f:recipes=pickle.load(f)
    with (here/'results/symbolic_v1/radial_recipes.pkl').open('rb') as f:replayed=pickle.load(f)
    assert recipes==replayed
    fine=np.load(here/'results/refined_grid/coefficients.npz')
    coarse=np.load(here/'results/maps_v1/coefficients.npz')
    independent=np.load(here/'results/maps_order28/coefficients.npz')
    exact=np.load(here/'results/maps_symbolic/coefficients.npz')
    summary=read('results/analysis_final/summary.json');controls=read('results/controls_v1/results.json')
    result={'exact_recipe_identity':True,'models':{},'source_hashes_unchanged':{}}
    with progress_run('WZW alpha final checks','Differentiate exact coefficients and separate finite-width and cutoff errors') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Independent model checks',total=2,unit='models') as task:
            for name in ['A','B']:
                row={};selected=summary['models'][name]['alpha_star'][13]
                base=PhysicalModel.load(here.parent/'results/probes_main',name).evaluate()
                truth=(base[:52]+1j*base[52:]).reshape(13,4)
                for alpha in [0.,selected]:
                    residuals=[];slopes=[];means=[]
                    for z in POSITIONS:
                        e=Engine(Law(),[alpha],z,28);rv=[];dv=[];mv=[]
                        for pattern in PATTERNS:
                            c,d=differentiated_recipe(e,recipes[name][pattern],alpha)
                            scale=probe_scale(pattern,z[:len(pattern)]);power=8192.**-np.arange(len(c))
                            rv.append(scale*(c[1:]@power[1:]));dv.append(scale*(d[1:]@power[1:]));mv.append(scale*c[0])
                        residuals.append(rv);slopes.append(dv);means.append(mv)
                    r=np.asarray(residuals).T;dr=np.asarray(slopes).T;gaussian=np.asarray(means).T
                    cutoff=gaussian-truth
                    slope=float(2*np.real(np.vdot(r,dr))/104)
                    bias2=float(np.sum(abs(r)**2)/104);cutoff2=float(np.sum(abs(cutoff)**2)/104)
                    cross=float(2*np.real(np.vdot(cutoff,r))/104)
                    total=float(np.sum(abs(cutoff+r)**2)/104)
                    assert np.isclose(total,bias2+cutoff2+cross,rtol=1e-13)
                    idx=int(np.argmin(abs(fine['alphas']-alpha)))
                    stored=fine['main_'+name][idx,:13,:,1:]@(8192.**-np.arange(1,8))
                    discrepancy=float(np.max(abs(stored-r)))
                    assert discrepancy<1e-8
                    row[str(alpha)]={'objective_derivative_from_integrals':slope,'finite_width_RMS':np.sqrt(bias2),
                        'cutoff_RMS':np.sqrt(cutoff2),'squared_error_cross_term':cross,'CFT_RMS':np.sqrt(total),
                        'exact_recipe_vs_fine_grid_max_difference':discrepancy}
                    if alpha==0:
                        fd=controls[name+'_alpha_zero_slopes'][0]
                        assert np.isclose(slope,fd,rtol=2e-6)
                # Two radial orders and two independent coefficient constructions.
                ix=int(np.argmin(abs(coarse['alphas']-1.05)))
                q=coarse['main_'+name][ix,:13]-independent['main_'+name][ix,:13]
                row['order20_vs28_at_alpha1.05_max_relative']=float(np.max(abs(q)/(1+abs(independent['main_'+name][ix,:13]))))
                assert row['order20_vs28_at_alpha1.05_max_relative']<1e-8
                row['all_map_entries_finite']=all(np.isfinite(exact[k]).all() for k in exact.files)
                assert row['all_map_entries_finite']
                result['models'][name]=row;task.advance()
        with run.task('Read-only source preservation',total=len(controls['source_hashes']),unit='files') as task:
            for path,record in controls['source_hashes'].items():
                current=hashlib.sha256(Path(path).read_bytes()).hexdigest()
                result['source_hashes_unchanged'][path]=current==record['sha256']
                assert current==record['sha256'];task.advance()
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
