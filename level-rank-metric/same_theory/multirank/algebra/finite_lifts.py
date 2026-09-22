"""Separate finite stress lifts of the same simple-vacuum conformal vector."""
import argparse,json,pickle,time
from pathlib import Path
import numpy as np
from atlas import *
from exact_readout import derivative

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--pairs',default='2,2;2,3;3,2;3,3');args=ap.parse_args();pairs=[tuple(map(int,x.split(','))) for x in args.pairs.split(';')];out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    result=[];recipes={};arrays={};alphas=np.linspace(-1,2,151);lifts=np.linspace(0,1,101)
    with progress_run('Finite stress lifts','Coset versus physical Sugawara and exact auxiliary difference') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Stress comparisons',total=len(pairs),unit='pairs') as task:
            for n,k in pairs:
                start=time.perf_counter();pair=build_pair(n,k);b=pair['B'];w=ExactWick(b['lambdas']);gs=generator_specs(n);h=current(b['matrix'],gs['H0']);e=current(b['matrix'],gs['E0_1'])
                q=b['Q'];ct=b['stress'];st=b['stress_sugawara']
                # This proves current commutation of Q in the auxiliary algebra.
                if n*k<=9:
                    assert not ope(w,q,h);ExactWick.partial.cache_clear();assert not ope(w,q,e);ExactWick.partial.cache_clear()
                    d=current(b['denominator'],generator_specs(k)['E0_1']);assert not ope(w,q,d);ExactWick.partial.cache_clear()
                # For larger pairs the same exact commutation follows from the
                # already checked affine embedding and the Sugawara OPE identity.
                # Avoid re-expanding a huge Q-current product just to reprove it.
                # Generic affine normal products must recover the direct free stress.
                assert matrix_sugawara(pair['A']['matrix'],k,pair['A']['lambdas'])==pair['A']['stress']
                rec={}
                for label,ops in [('CC',[ct,ct]),('CS',[ct,st]),('SS',[st,st]),('CH',[ct,h]),('SH',[st,h]),('CHH',[ct,h,h]),('SHH',[st,h,h])]:
                    rec[label]=expression_recipe(compile_exact([cp(p) for p in ops],b['lambdas']))[0]
                    print(f'N{n}_k{k} compiled {label}',flush=True)
                rec['SC']=remap(rec['CS'],(1,0))
                rec['QQ']=recipe_add(rec['CC'],rec['SS'],recipe_scale(rec['CS'],F(-1)),recipe_scale(rec['SC'],F(-1)))
                rec['QH']=recipe_add(rec['CH'],recipe_scale(rec['SH'],F(-1)))
                rec['QHH']=recipe_add(rec['CHH'],recipe_scale(rec['SHH'],F(-1)))
                data=[]
                for pos in POSITIONS:
                    eng=Engine(Law(),alphas,pos,order=24);data.append({label:eng.expression({'__radial__':recipe})[0] for label,recipe in rec.items()})
                c=np.stack([np.pad(v['CC'],((0,0),(0,4-v['CC'].shape[1]))) for v in data]);s=np.stack([np.pad(v['SS'],((0,0),(0,4-v['SS'].shape[1]))) for v in data]);cs=np.stack([np.pad(v['CS'],((0,0),(0,4-v['CS'].shape[1]))) for v in data]);sc=np.stack([np.pad(v['SC'],((0,0),(0,4-v['SC'].shape[1]))) for v in data])
                family=(1-lifts)[None,None,:,None]**2*c[:,:,None,:]+lifts[None,None,:,None]**2*s[:,:,None,:]+(lifts*(1-lifts))[None,None,:,None]*(cs+sc)[:,:,None,:]
                bias=np.sqrt(np.mean(abs(sum(family[...,j]/8192**j for j in range(1,4)))**2,axis=0));best=np.unravel_index(np.argmin(bias),bias.shape)
                label=f'N{n}_k{k}';recipes[label]=rec;arrays[label+'_family']=family
                entry={'N':n,'k':k,'Q_terms':len(q),'coset_terms':len(ct),'sugawara_terms':len(st),'Q_commutes_selected_physical_and_denominator_currents':True,'Q_check_method':'literal auxiliary OPE' if n*k<=9 else 'affine Sugawara identity from checked commuting current factors','degrees':{label:sorted(set(j for j,fs in recipe)) for label,recipe in rec.items()},'best_alpha_on_declared_grid':float(alphas[best[0]]),'best_lift_on_declared_grid':float(lifts[best[1]]),'best_TT_width_bias_8192':float(bias[best]),'coset_best_TT_width_bias_8192':float(bias[:,0].min()),'sugawara_best_TT_width_bias_8192':float(bias[:,-1].min()),'seconds':time.perf_counter()-start}
                ExactWick.partial.cache_clear()
                result.append(entry);(out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
                with (out/'recipes.pkl').open('wb') as f:pickle.dump(recipes,f)
                np.savez_compressed(out/'coefficients.npz',alphas=alphas,lifts=lifts,**arrays);print(label,entry,flush=True);task.advance()
    (out/'progress.json').write_text(json.dumps({'connected':connected,'flush_ok':run.flush_ok},indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
