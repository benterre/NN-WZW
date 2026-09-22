"""Deterministic readout hashes and independent integration refinement."""
import argparse,json,pickle,time
from pathlib import Path
import numpy as np
from atlas import *
from large_cartan import build_large_pair,diagonal_parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);args=ap.parse_args();root=Path(args.input)
    registry=json.loads((root/'registry.json').read_text(encoding='utf-8'))
    with (root/'recipes.pkl').open('rb') as f:recipes=pickle.load(f)
    arrays=np.load(root/'coefficients.npz');alpha=arrays['alpha'];indices=[int(np.argmin(abs(alpha-a))) for a in [-1,0,1.05,2]];checks=[]
    with progress_run('Multirank independent checks','Reproducible readout hashes and refined finite-annulus integration') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Pair verification',total=len(registry),unit='pairs') as task:
            for entry in registry:
                n,k=entry['N'],entry['k'];start=time.perf_counter();label=f'N{n}_k{k}'
                if n*k<=12:pair=build_pair(n,k);scope='full current matrix plus baseline coset and alternative physical stress'
                else:pair=build_large_pair(n,k);scope='complete Cartan generator span only'
                entry['readout_hashes']={rep:stable_hash((model['matrix'],model['lambdas'],model.get('stress'),model.get('stress_sugawara'))) for rep,model in pair.items()};entry['readout_hash_scope']=scope;entry['readout_hash_protocol']='SHA256(repr((matrix,lambdas,stress_or_None,physical_stress_or_None))), rational ordered insertion representation; excludes runtime data'
                maxabs=maxrel=0.
                for rep in ['A','B']:
                    for j,z in enumerate(POSITIONS):
                        engine=Engine(Law(),alpha[indices],z,order=32)
                        for q,(key,recipe) in enumerate(recipes[label][rep].items()):
                            fine,_=engine.expression({'__radial__':recipe});coarse=arrays[label+'_'+rep][j,q,indices,:fine.shape[-1]];err=np.max(abs(coarse-fine));maxabs=max(maxabs,float(err));maxrel=max(maxrel,float(err/max(1.,np.max(abs(fine)))))
                checks.append({'N':n,'k':k,'max_absolute_coefficient_refinement_difference':maxabs,'max_relative_or_unit_scaled_difference':maxrel,'seconds':time.perf_counter()-start});parent.cache_clear();ExactWick.partial.cache_clear();task.advance()
    (root/'registry.json').write_text(json.dumps(registry,indent=2)+'\n',encoding='utf-8');(root/'independent_checks.json').write_text(json.dumps({'quadrature_orders':[24,32],'alpha_indices':indices,'checks':checks,'relay_connected':connected,'relay_flush_ok':run.flush_ok},indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
