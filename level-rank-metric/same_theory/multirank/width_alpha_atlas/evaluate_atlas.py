"""Evaluate every dense bias-map cell from complete finite-width coefficients."""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from grid import integer_widths,polynomial_delta,polynomial_floor,summarize_minima
HERE=Path(__file__).resolve().parent
ALG=HERE.parent/'algebra';ROOT=HERE.parents[3]
sys.path.insert(0,str(ALG));sys.path.insert(0,str(ROOT))
from analyze_atlas import descriptions,normalized
from atlas import cartan_vectors,POSITIONS
from direct_wzw_progress import progress_run


def labels(n):
    hs=cartan_vectors(n);last=len(hs)-1
    pats=[('HH',(i,i),False) for i in range(len(hs))]
    pats += [('HHH',(0,min(1,last),last),False),('HHHH',(0,0,last,last),False),('connected_HHHH',(0,0,last,last),True)]
    if len(hs)>1:pats.append(('mixed_HH',(0,last),False))
    out={}
    for ix,(kind,indices,connected) in enumerate(pats):
        out[f'{kind}_{ix}']=('connected ' if connected else '')+'<'+', '.join('J[H'+str(i)+']' for i in indices)+'>'
    out.update(EF='<J[E01], J[E10]>',HEF='<J[H0], J[E01], J[E10]>',EFEF='<J[E01], J[E10], J[E01], J[E10]>',root_cycle='<J[E01], J[E12], J[E20]>',TT='<T, T>',TH='<T, J[H0]>',TEF='<T, J[E01], J[E10]>')
    return out


def map_specs(row,keys):
    n,k=row['N'],row['k'];prefix=f'N{n}_k{k}';desc=descriptions(n);lab=labels(n)
    scope='Cartan-sector only' if row['Nk']>12 else 'Selected current/stress bank'
    # Registry, rather than parent size, is the final scope authority.
    if not row['scopes']['A']['stress_constructed']:scope='Cartan-sector only'
    shared={'N':n,'k':k,'scope':scope,'readout':'Frozen direct currents / full parent currents and baseline coset stress','pool_counts':{'A':row['feature_pools_A'],'B':row['feature_pools_B']}}
    out=[]
    for key in keys:
        for cfg in range(2):
            out.append(dict(shared,id=f'{prefix}_{key}_config{cfg+1}',kind='component',family=desc[key]['sector'],component_label=lab[key],config_label=f'Configuration {cfg+1}',metric_label='Engineering- and generator-scaled complex magnitude',keys=[key],configs=[cfg],scale_group='component_'+desc[key]['sector']))
    sectors=sorted(set(desc[key]['sector'] for key in keys))
    for sector in sectors:
        ids=[key for key in keys if desc[key]['sector']==sector]
        out.append(dict(shared,id=f'{prefix}_{sector}_main',kind='sector',family=sector,component_label='; '.join(lab[key] for key in ids),config_label='RMS over configurations 1 and 2',metric_label='Fixed realified RMS: mean |scaled Delta|^2 / 2 across positions and components',keys=ids,configs=[0,1],scale_group='sector_'+sector))
    out.append(dict(shared,id=f'{prefix}_aggregate_main',kind='aggregate',family='aggregate',component_label='Equal-weight mean of the included sector RMS squares',config_label='RMS over configurations 1 and 2',metric_label='Fixed equal-sector-weight realified RMS; not a full color-tensor bank',keys=keys,configs=[0,1],sectors=sectors,scale_group='aggregate_'+('cartan' if scope=='Cartan-sector only' else 'core')))
    return out


def evaluate_map(spec,delta,floors,zero,keys,n):
    ix=[keys.index(key) for key in spec['keys']];cfg=spec['configs']
    d=delta[np.ix_(cfg,ix)];f=floors[np.ix_(cfg,ix)]
    exact=bool(np.all(zero[ix]))
    if spec['kind']=='component':e=np.abs(d[0,0]);floor=f[0,0]
    elif spec['kind']=='sector':
        e=np.sqrt(np.mean(abs(d)**2,axis=(0,1))/2);floor=np.sqrt(np.mean(f*f,axis=(0,1))/2)
    else:
        desc=descriptions(n);es=[];fs=[]
        for sector in spec['sectors']:
            ids=[j for j,key in enumerate(spec['keys']) if desc[key]['sector']==sector]
            es.append(np.mean(abs(d[:,ids])**2,axis=(0,1))/2)
            fs.append(np.mean(f[:,ids]**2,axis=(0,1))/2)
        e=np.sqrt(np.mean(es,axis=0));floor=np.sqrt(np.mean(fs,axis=0))
    return e,floor,np.full(e.shape,exact,dtype=bool)


def run(coefficients,output,pairs=None):
    output.mkdir(parents=True,exist_ok=False);(output/'maps').mkdir()
    registry=json.loads((ALG/'results/registry.json').read_text(encoding='utf-8'))
    if pairs:registry=[r for r in registry if f"N{r['N']}_k{r['k']}" in pairs]
    widths=integer_widths();maps=[];timing=time.perf_counter()
    manifest={'Q':301,'widths':widths.tolist(),'width_evaluation':'Every integer width evaluated from every retained inverse-width power; analytic expectations, not simulated networks','metric':'Preserved multirank fixed generator/engineering scales; individual magnitude, sector realified RMS, aggregate equal-sector RMS','floor':'Empirical coefficient quadrature-refinement indicator plus conservative floating summation estimate; not rigorous integration intervals','cell_status':{'0':'resolved','1':'exact recipe zero','2':'at/below numerical resolution','3':'failed/nonfinite'},'near_optimal_rule':'E(alpha,m) <= 1.05 min_alpha E + floor(alpha,m) + floor(argmin,m)','source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'grid.py',ALG/'analyze_atlas.py',ALG/'results/registry.json']},'maps':maps}
    with progress_run('WZW 301 by 301 bias maps','Complete complex finite-width polynomials at distinct alpha and integer-width coordinates') as progress:
        manifest['relay_connected']=progress.wait_connected(timeout=10)
        with progress.task('Rank-level map datasets',total=len(registry),unit='pairs') as task:
            for row in registry:
                pair=f"N{row['N']}_k{row['k']}";source=coefficients/(pair+'.npz')
                meta=json.loads((coefficients/(pair+'.json')).read_text(encoding='utf-8'))
                keys=list(row['scopes']['A']['sectors'])
                with np.load(source) as raw:
                    alpha=raw['alpha'];assert len(np.unique(alpha))==301 and 0 in alpha
                    manifest['alphas']=alpha.tolist();manifest['law']=meta.get('law',{'ir':.03,'uv':24.,'eps':.3,'p0':1.})
                    manifest['positions']=[[[z.real,z.imag] for z in zs] for zs in POSITIONS]
                    pairdata={}
                    for rep in ['A','B']:
                        c=normalized(raw['coeff_'+rep],row['N'],keys,POSITIONS)
                        # The normalization is complex; propagate a nonnegative absolute floor.
                        factors=np.abs(normalized(np.ones_like(raw['coeff_'+rep]),row['N'],keys,POSITIONS))
                        ce=raw['coeff_error_'+rep]*factors
                        pairdata[rep]=(polynomial_delta(c,widths),polynomial_floor(c,ce,widths),np.all(raw['exact_zero_'+rep][:,1:],axis=-1))
                    for spec in map_specs(row,keys):
                        arrays={'widths':widths,'alphas':alpha}
                        spec['coefficient_file']=str(source.relative_to(HERE)) if source.is_relative_to(HERE) else str(source)
                        spec['coefficient_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
                        for rep in ['A','B']:
                            e,f,z=evaluate_map(spec,*pairdata[rep],keys,row['N'])
                            assert e.shape==f.shape==z.shape==(301,301)
                            arrays.update({'error_'+rep:e,'error_floor_'+rep:f,'exact_zero_'+rep:z})
                            arrays.update({key+'_'+rep:value for key,value in summarize_minima(alpha,e,f,z).items()})
                        spec['data_file']='maps/'+spec['id']+'.npz'
                        np.savez_compressed(output/spec['data_file'],**arrays)
                        spec['data_sha256']=hashlib.sha256((output/spec['data_file']).read_bytes()).hexdigest()
                        maps.append(spec)
                (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');task.advance()
    manifest['relay_flush_ok']=progress.flush_ok;manifest['seconds']=time.perf_counter()-timing
    manifest['map_count']=len(maps);manifest['error_values_per_panel']=301*301
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'maps':len(maps),'Q':301,'seconds':manifest['seconds'],'connected':manifest['relay_connected'],'flush':manifest['relay_flush_ok']}))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--coefficients',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--pairs',nargs='*');a=ap.parse_args();run(a.coefficients.resolve(),a.output.resolve(),a.pairs)
