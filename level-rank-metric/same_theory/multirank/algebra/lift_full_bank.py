"""Finite stress lifts in the unchanged original 52-complex-component bank."""
import argparse,json,pickle
from pathlib import Path
import numpy as np
from atlas import *
from exact_readout import exact_models
from build_probes import PATTERNS,POSITIONS as ORIGINAL_POSITIONS
from run_maps import FRESH,EXTRA
from physical import probe_scale

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    with (BASE/'results/exact_readout/radial_recipes.pkl').open('rb') as f:frozen=pickle.load(f)['B']
    with (HERE/'lift_results/recipes.pkl').open('rb') as f:stress=pickle.load(f)['N2_k3']
    models=exact_models();b=build_pair(2,3)['B'];ops={**dict(enumerate(models['B']['currents'])),'T':cp(b['stress_sugawara'])};assert cp(b['stress'])==models['B']['stress']
    recipes={'coset':dict(frozen),'physical':dict(frozen),'midpoint':dict(frozen)};alpha=np.array([0.,1.04]);m=8192;arrays={};rows=[]
    with progress_run('Physical stress lifts in original bank','Unchanged current readouts, original metric, and independent Ward positions') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Changed stress recipes',total=4,unit='patterns') as task:
            for pat in [('T','T'),('T',2),('T',0,0),('T',1,1)]:
                rs=expression_recipe(compile_exact([ops[i] for i in pat],b['lambdas']))[0]
                recipes['physical'][pat]=rs
                if pat==('T','T'):
                    assert stress['CC']==frozen[pat];assert stress['SS']==rs
                    recipes['midpoint'][pat]=recipe_scale(recipe_add(*(stress[key] for key in ['CC','CS','SC','SS'])),F(1,4))
                else:recipes['midpoint'][pat]=recipe_scale(recipe_add(frozen[pat],rs),F(1,2))
                task.advance()
        with run.task('Independent position banks',total=2,unit='banks') as task:
            for where,positions,patterns in [('original',ORIGINAL_POSITIONS,PATTERNS),('fresh',FRESH,PATTERNS+EXTRA)]:
                for lift,bank in recipes.items():
                    cs=[]
                    for z in positions:
                        eng=Engine(Law(),alpha,z,order=32);cc=[]
                        for pat in patterns:
                            c,_=eng.expression({'__radial__':bank[pat]});cc.append(np.pad(c,((0,0),(0,5-c.shape[1])))*probe_scale(pat,z))
                        cs.append(np.stack(cc))
                    c=np.stack(cs);arrays[where+'_'+lift]=c;delta=sum(c[...,j]/m**j for j in range(1,5));mu=c[...,0]+delta
                    for ai,a in enumerate(alpha):
                        sectors={}
                        for pat,target in [(('T','T'),.9),(('T',2),0.),(('T',0,0),1.5),(('T',1,1),1.5)]:
                            if pat not in patterns:continue
                            ix=patterns.index(pat);sectors[str(pat)]={'exact_degrees':sorted(set(j for j,fs in bank[pat])),'width_RMS':float(np.sqrt(np.mean(abs(delta[:,ix,ai])**2)/2)),'regulated_Gaussian_to_CFT_RMS':float(np.sqrt(np.mean(abs(c[:,ix,ai,0]-target)**2)/2)),'finite_mean_to_CFT_RMS':float(np.sqrt(np.mean(abs(mu[:,ix,ai]-target)**2)/2))}
                        rows.append({'positions':where,'lift':lift,'alpha':float(a),'width':m,'full_bank_width_RMS':float(np.sqrt(np.mean(abs(delta[:,:,ai])**2)/2)),'stress_sectors':sectors})
                task.advance()
    with (out/'recipes.pkl').open('wb') as f:pickle.dump(recipes,f)
    np.savez_compressed(out/'coefficients.npz',alpha=alpha,**arrays)
    (out/'results.json').write_text(json.dumps({'original_complex_dimension':52,'original_real_metric':'I/104 after exactly the frozen engineering scales','fresh_complex_dimension':64,'fresh_real_metric':'I/128 after same analytic scales','target_note':'Each width error uses its own regulated Gaussian mean. Stress Ward targets are common continuum values; their large cutoff mismatch is retained.','relay_connected':connected,'relay_flush_ok':run.flush_ok,'rows':rows},indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
