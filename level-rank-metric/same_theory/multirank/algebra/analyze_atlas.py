"""Fixed analytic metric summaries of the exact selected-sector atlas."""
import argparse,json,pickle,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from atlas import *
from physical import probe_scale

def descriptions(n):
    hs=cartan_vectors(n);pats=[('HH',(i,i),False) for i in range(len(hs))]
    pats += [('HHH',(0,min(1,len(hs)-1),len(hs)-1),False),('HHHH',(0,0,len(hs)-1,len(hs)-1),False),('connected_HHHH',(0,0,len(hs)-1,len(hs)-1),True)]
    if len(hs)>1:pats.append(('mixed_HH',(0,len(hs)-1),False))
    out={}
    for ix,(kind,inds,conn) in enumerate(pats):out[f'{kind}_{ix}']={'pattern':('J',)*len(inds),'sector':'connected_JJJJ' if conn else 'J'*len(inds),'norm':float(product_tuple(2*sum(x*x for x in hs[i]) for i in inds))**.5}
    out.update(EF={'pattern':('J','J'),'sector':'JJ','norm':2.},HEF={'pattern':('J','J','J'),'sector':'JJJ','norm':2.},EFEF={'pattern':('J',)*4,'sector':'JJJJ','norm':4.},root_cycle={'pattern':('J',)*3,'sector':'JJJ','norm':2**1.5},TT={'pattern':('T','T'),'sector':'TT','norm':1.},TH={'pattern':('T','J'),'sector':'TJ','norm':1.},TEF={'pattern':('T','J','J'),'sector':'TJJ','norm':2.})
    return out

def normalized(c,n,keys,positions):
    desc=descriptions(n);sc=np.array([[probe_scale(desc[key]['pattern'],z)/desc[key]['norm'] for key in keys] for z in positions])
    return c*sc[:,:,None,None]

def metrics(c,m,n,keys):
    delta=sum(c[...,j]/float(m)**j for j in range(1,c.shape[-1]));sq=abs(delta)**2/2
    desc=descriptions(n);sectors=sorted(set(desc[key]['sector'] for key in keys));sector=np.stack([sq[:,[i for i,key in enumerate(keys) if desc[key]['sector']==s]].mean(axis=(0,1)) for s in sectors])
    return {'intensive':np.sqrt(sector.mean(axis=0)),'extensive':np.sqrt(sq.sum(axis=1).mean(axis=0)),'worst':np.sqrt(sq.max(axis=(0,1))),'sectors':dict(zip(sectors,np.sqrt(sector)))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);args=ap.parse_args();inp=Path(args.input);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    registry=json.loads((inp/'registry.json').read_text(encoding='utf-8'));data=np.load(inp/'coefficients.npz');alpha=data['alpha'];width=data['width'];budgets=np.array([4096,16384,65536,262144,1048576]);design={'engineering_scale':'frozen same_theory probe_scale','generator_scale':'divide each current by sqrt(2 Tr(t t_dagger)), no k-dependent rescaling','extensive':'sum squared fixed component residuals, average positions and real/imag coordinates','intensive':'equal weight to included sectors, mean components within each sector','widths':width.tolist(),'equal_feature_budgets':budgets.tolist(),'alpha_grid':alpha.tolist(),'scope':'exact selected current/stress sectors; not a full tensor bank; deterministic width bias only'}
    payload=json.dumps(design,sort_keys=True,indent=2)+'\n';(out/'metric_protocol.json').write_text(payload,encoding='utf-8');summary=[];curves={}
    with progress_run('Multirank metric summaries','Analytic fixed scales and exact finite-width coefficient evaluation') as run:
        connected=run.wait_connected(timeout=10)
        with run.task('Pair figures and metrics',total=len(registry),unit='pairs') as task:
            for row in registry:
                n,k=row['N'],row['k'];label=f'N{n}_k{k}';pair={};heat=[]
                for rep in ['A','B']:
                    keys=list(row['scopes'][rep]['sectors']);c=normalized(data[label+'_'+rep],n,keys,POSITIONS);grid=np.stack([metrics(c,m,n,keys)['intensive'] for m in width]);heat.append(grid)
                    m8192=metrics(c,8192,n,keys);idx=int(np.argmin(m8192['intensive']));i0=int(np.argmin(abs(alpha)));cost=[]
                    for budget in budgets:
                        m=max(1,int(budget//row['feature_pools_'+rep]));met=metrics(c,m,n,keys);best=int(np.argmin(met['intensive']));cost.append({'total_feature_budget':int(budget),'width':m,'used_features':m*row['feature_pools_'+rep],'selected_alpha':float(alpha[best]),'intensive_bias':float(met['intensive'][best]),'alpha_zero_bias':float(met['intensive'][i0])})
                    pair[rep]={'selected_alpha_8192':float(alpha[idx]),'bias_8192':float(m8192['intensive'][idx]),'bias_8192_alpha_zero':float(m8192['intensive'][i0]),'extensive_bias_at_selected':float(m8192['extensive'][idx]),'worst_component_at_selected':float(m8192['worst'][idx]),'sector_bias_at_selected':{s:float(x[idx]) for s,x in m8192['sectors'].items()},'alpha_star_by_width':alpha[np.argmin(grid,axis=1)].tolist(),'equal_feature_budget':cost}
                    curves[label+'_'+rep]=grid
                summary.append({'N':n,'k':k,'parent':n*k,'scope':'root and stress selected sectors' if n*k<=12 else 'complete Cartan span and selected Cartan tensors','A':pair['A'],'B':pair['B']})
                vals=np.log10(np.maximum(np.stack(heat),1e-16));lo,hi=np.percentile(vals,[2,98]);fig,axes=plt.subplots(1,2,figsize=(9,3.4),constrained_layout=True)
                for i,ax in enumerate(axes):
                    im=ax.imshow(vals[i],aspect='auto',origin='lower',extent=[alpha[0],alpha[-1],-.5,len(width)-.5],vmin=lo,vmax=hi,cmap='viridis');ax.set(yticks=np.arange(len(width)),yticklabels=width,xlabel='spectral alpha',ylabel='width per pool',title=['Direct','Full parent'][i]);ax.plot(alpha[np.argmin(heat[i],axis=1)],np.arange(len(width)),'w.-')
                fig.colorbar(im,ax=axes,label='log10 intensive width bias');fig.suptitle(f'SU({n}) level {k}: '+summary[-1]['scope']);fig.savefig(out/f'{label}.png',dpi=140);plt.close(fig);task.advance()
        fig,ax=plt.subplots(figsize=(11,4),constrained_layout=True);x=np.arange(len(summary));ax.plot(x,[r['A']['selected_alpha_8192'] for r in summary],'o-',label='Direct');ax.plot(x,[r['B']['selected_alpha_8192'] for r in summary],'s-',label='Parent');ax.set(xticks=x,xticklabels=[f"{r['N']},{r['k']}" for r in summary],ylabel='grid minimizer alpha at width 8192',xlabel='ordered (N,k)');ax.tick_params(axis='x',rotation=60);ax.axvline(13.5,color='gray',ls='--');ax.legend();fig.savefig(out/'alpha_star_atlas.png',dpi=160);plt.close(fig)
    (out/'summary.json').write_text(json.dumps({'protocol_sha256':hashlib.sha256(payload.encode()).hexdigest(),'pairs':summary,'relay_connected':connected,'relay_flush_ok':run.flush_ok},indent=2)+'\n',encoding='utf-8');np.savez_compressed(out/'curves.npz',alpha=alpha,width=width,**curves)

if __name__=='__main__':main()
