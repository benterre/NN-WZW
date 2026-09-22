"""CPU finite-annulus descendants, exact recipes and genuinely evaluated 301² grids."""
from __future__ import annotations
import argparse, hashlib, json, pickle, sys, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ATLAS=HERE.parent
ROOT=ATLAS.parents[3]
sys.path[:0]=[str(ATLAS),str(ROOT)]
from coefficient_engine import SOURCE, ALPHA_SOURCE, alpha_grid, integration_pass, sha256
from alpha_law import Law
from grid import integer_widths, polynomial_delta, polynomial_floor, summarize_minima
from derivative_recipes import descendants
from direct_wzw_progress import progress_run

SPECS={
 'dJH_dJH':('HH_0',(1,1),'dJ_dJ','<∂J[H0], ∂J[H0]>',2,1),
 'd2JH_d2JH':('HH_0',(2,2),'d2J_d2J','<∂²J[H0], ∂²J[H0]>',2,1),
 'dT_dT':('TT',(1,1),'dT_dT','<∂T, ∂T>',4,1),
 'd2T_d2T':('TT',(2,2),'d2T_d2T','<∂²T, ∂²T>',4,1),
 'dJE_dJF':('EF',(1,1),'dJ_dJ','<∂J[E01], ∂J[E10]>',2,2),
 'd2JE_d2JF':('EF',(2,2),'d2J_d2J','<∂²J[E01], ∂²J[E10]>',2,2),
}

def assemble(recipe,products,q,degrees):
    value=np.zeros((q,degrees),complex); correction=np.zeros_like(value)
    absolute=np.zeros_like(value.real); zero=np.ones(degrees,bool)
    for (j,fs),(real,imag) in recipe.items():
        term=complex(float(real),float(imag))*products[fs]
        y=term-correction[:,j];new=value[:,j]+y
        correction[:,j]=(new-value[:,j])-y;value[:,j]=new
        absolute[:,j]+=abs(term);zero[j]=False
    return value,absolute,zero

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--stress-bank',type=Path,default=HERE/'stress_work/production/recipes.pkl')
    ap.add_argument('--pairs',default='all')
    args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    (out/'coefficients').mkdir();(out/'data/maps').mkdir(parents=True)
    started=time.perf_counter();cpu=time.process_time()
    with (SOURCE/'recipes.pkl').open('rb') as f:original=pickle.load(f)
    with args.stress_bank.open('rb') as f:stress=pickle.load(f)
    registry=json.loads((SOURCE/'registry.json').read_text(encoding='utf-8'))
    if args.pairs!='all':registry=[r for r in registry if f"N{r['N']}_k{r['k']}" in args.pairs.split(',')]
    inherited=json.loads((SOURCE/'metadata.json').read_text(encoding='utf-8'))
    positions=[np.array([complex(*z) for z in zs]) for zs in inherited['positions']]
    law=Law(**inherited['law']);alphas=alpha_grid();widths=integer_widths()
    banks={}
    for row in registry:
        label=f"N{row['N']}_k{row['k']}";banks[label]={'A':{},'B':{}}
        for rep in 'AB':
            if 'TT' in original[label][rep]:assert stress[label][rep]==original[label][rep]['TT']
            for key,(base,orders,*_) in SPECS.items():
                if base=='EF' and base not in original[label][rep]:continue
                recipe=stress[label][rep] if base=='TT' else original[label][rep][base]
                banks[label][rep][key]=descendants(recipe,orders)
    recipes=[recipe for bank in banks.values() for rep in bank.values() for recipe in rep.values()]
    degrees=1+max(j for recipe in recipes for j,fs in recipe)
    with (out/'recipes.pkl').open('wb') as f:pickle.dump(banks,f)
    sources=[SOURCE/'recipes.pkl',SOURCE/'registry.json',SOURCE/'metadata.json',args.stress_bank.resolve(),
             HERE/'derivative_recipes.py',Path(__file__),ATLAS/'grid.py',ATLAS/'coefficient_engine.py',
             ALPHA_SOURCE/'coefficients.py',ALPHA_SOURCE/'alpha_law.py']
    hashes={str(p.relative_to(ROOT)):sha256(p) for p in sources}
    protocol={'schema':'finite_annulus_wirtinger_descendants_v1','Q':301,'alphas':alphas.tolist(),'widths':widths.tolist(),
      'law':inherited['law'],'positions':inherited['positions'],'specifications':SPECS,'degree_count':degrees,
      'derivative':'Endpoint Wirtinger derivative (dx-i dy)/2 on the raw finite-annulus correlator, before physical scaling',
      'normalization':'(z1-z2)^(h1+h2+d1+d2) / product sqrt(2 Tr(t t†)); hJ=1,hT=2; HH0 norm=1, EF norm=2, TT norm=1',
      'reference':'Own infinite-width Gaussian-elementary expectation at the identical finite regulator, differentiated identically',
      'pool_law':'Canonical independent scalar and ghost frequency pools',
      'stress':'A: canonical direct T; B: full affine parent-minus-denominator coset T',
      'quadratures':[[32,.35],[40,.35],[48,.175]],'nominal_quadrature':[48,.175],
      'floor':'max(|order40-order32|,|order48_halfstep-order40|)+32 eps absolute term sum, empirical not certified',
      'recipe_sha256':sha256(out/'recipes.pkl'),'source_sha256':hashes}
    (out/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    protocol_hash=sha256(out/'PROTOCOL.json')
    manifest={'Q':301,'widths':widths.tolist(),'alphas':alphas.tolist(),'law':inherited['law'],'positions':inherited['positions'],
      'width_evaluation':'Every retained inverse-width power, evaluated analytically at every width; no width or alpha interpolation',
      'metric':'Magnitude of the complex engineering- and generator-normalized descendant bias',
      'reference':protocol['reference'],'derivative':protocol['derivative'],'normalization':protocol['normalization'],
      'floor':protocol['floor'],'cell_status':{'0':'resolved','1':'exact recipe zero','2':'at/below numerical resolution','3':'failed/nonfinite'},
      'near_optimal_rule':'E <= 1.05 minimum E + local floor + floor at minimum','protocol_sha256':protocol_hash,
      'source_sha256':hashes,'maps':[]}
    metadata={'protocol_sha256':protocol_hash,'degree_count':degrees,'coefficient_axis':'[position, component, alpha, inverse_width_power]',
              'alpha_count':301,'law':inherited['law'],'positions':inherited['positions'],'pairs':[]}
    with progress_run('WZW current and stress derivative atlas','Exact finite-width descendants for all29 pairs; CPU quadrature and301×301 arrays') as run:
        metadata['relay_connected']=run.wait_connected(timeout=10)
        coarse,ci=integration_pass(law,alphas,positions,recipes,32,.35,run)
        middle,mi=integration_pass(law,alphas,positions,recipes,40,.35,run)
        fine,fi=integration_pass(law,alphas,positions,recipes,48,.175,run)
        metadata['quadratures']=[ci,mi,fi]
        with run.task('Derivative coefficient and map files',total=len(registry),unit='pairs') as task:
            for row in registry:
                label=f"N{row['N']}_k{row['k']}";bank=banks[label];keys=list(bank['A']);assert keys==list(bank['B'])
                arrays={'alpha':alphas};diagnostics={};pairdata={}
                for rep in 'AB':
                    shape=(len(positions),len(keys),len(alphas),degrees)
                    coeff=np.zeros(shape,complex);absolute=np.zeros(shape);d1=np.zeros(shape);d2=np.zeros(shape)
                    zero=np.ones((len(keys),degrees),bool)
                    for cfg in range(len(positions)):
                        for ix,key in enumerate(keys):
                            v,a,z=assemble(bank[rep][key],fine[cfg],301,degrees)
                            v0=assemble(bank[rep][key],coarse[cfg],301,degrees)[0]
                            v1=assemble(bank[rep][key],middle[cfg],301,degrees)[0]
                            coeff[cfg,ix]=v;absolute[cfg,ix]=a;zero[ix]=z
                            d1[cfg,ix]=abs(v1-v0);d2[cfg,ix]=abs(v-v1)
                    err=np.maximum(d1,d2)+32*np.finfo(float).eps*absolute
                    for name,arr in [('coeff',coeff),('coeff_error',err),('absolute_term_sum',absolute),('exact_zero',zero),('quadrature_delta_32_40',d1),('quadrature_delta_40_48_halfstep',d2)]:arrays[name+'_'+rep]=arr
                    assert np.isfinite(coeff).all() and np.isfinite(err).all()
                    diagnostics[rep]={'max_scaled_quadrature_32_40':float(np.max(d1/np.maximum(1,abs(coeff)))),
                       'max_scaled_quadrature_40_48_halfstep':float(np.max(d2/np.maximum(1,abs(coeff)))),
                       'max_scaled_error_indicator':float(np.max(err/np.maximum(1,abs(coeff)))),
                       'exact_zero_components':[key for ix,key in enumerate(keys) if zero[ix,1:].all()]}
                    scale=np.array([[(zs[0]-zs[1])**(SPECS[key][4]+sum(SPECS[key][1]))/SPECS[key][5] for key in keys] for zs in positions])[:,:,None,None]
                    pairdata[rep]=(polynomial_delta(coeff*scale,widths),polynomial_floor(coeff*scale,err*abs(scale),widths),zero[:,1:].all(axis=1))
                source=out/'coefficients'/f'{label}.npz';np.savez_compressed(source,**arrays)
                pairmeta={'pair':label,'component_keys':keys,'array_shape':list(arrays['coeff_A'].shape),'diagnostics':diagnostics,'law':inherited['law'],'positions':inherited['positions'],'protocol_sha256':protocol_hash}
                (out/'coefficients'/f'{label}.json').write_text(json.dumps(pairmeta,indent=2)+'\n',encoding='utf-8')
                metadata['pairs'].append(pairmeta)
                for ix,key in enumerate(keys):
                    base,orders,family,component,h,norm=SPECS[key]
                    for cfg in range(len(positions)):
                        mid=f'{label}_{key}_config{cfg+1}'
                        spec={'id':mid,'N':row['N'],'k':row['k'],'scope':'Derivative current and canonical stress bank',
                          'readout':'Direct currents and stress / parent currents and full affine parent-minus-denominator coset stress',
                          'pool_counts':{'A':row['feature_pools_A'],'B':row['feature_pools_B']},'kind':'component','family':family,
                          'component_label':component,'config_label':f'Configuration {cfg+1}','metric_label':'Engineering- and generator-scaled complex magnitude',
                          'keys':[key],'configs':[cfg],'scale_group':'component_'+family,'derivative_orders':list(orders),'base_component':base,
                          'coefficient_file':'coefficients/'+source.name,'coefficient_sha256':sha256(source),
                          'data_file':f'maps/{mid}.npz','normalization_power':h+sum(orders),'generator_norm':norm}
                        data={'widths':widths,'alphas':alphas}
                        for rep in 'AB':
                            delta,floors,zeros=pairdata[rep];e=abs(delta[cfg,ix]);f=floors[cfg,ix];z=np.full(e.shape,zeros[ix],bool)
                            assert len(np.unique(widths))==len(np.unique(alphas))==301
                            assert e.shape==f.shape==z.shape==(301,301)
                            data.update({'error_'+rep:e,'error_floor_'+rep:f,'exact_zero_'+rep:z})
                            data.update({k+'_'+rep:v for k,v in summarize_minima(alphas,e,f,z).items()})
                        target=out/'data'/spec['data_file'];np.savez_compressed(target,**data)
                        spec['data_sha256']=sha256(target);manifest['maps'].append(spec)
                print(label,'components',len(keys),'max scaled indicator',max(d['max_scaled_error_indicator'] for d in diagnostics.values()),flush=True)
                task.advance()
    metadata.update(relay_flush_ok=run.flush_ok,shutdown_timeout_seconds=run.shutdown_timeout_used,wall_seconds=time.perf_counter()-started,cpu_seconds=time.process_time()-cpu,status='complete')
    manifest.update(map_count=len(manifest['maps']),error_values_per_panel=90601,relay_connected=metadata['relay_connected'],relay_flush_ok=run.flush_ok)
    (out/'coefficients/metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    (out/'data/manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'pairs':len(registry),'maps':len(manifest['maps']),'degree_count':degrees,'seconds':metadata['wall_seconds'],'connected':metadata['relay_connected'],'flush':run.flush_ok}),flush=True)

if __name__=='__main__':main()

