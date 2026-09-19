"""Numerical tables and publication figures from exact finite-width coefficients."""
import argparse,json,pickle,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from coefficients import PATTERNS,POSITIONS
from alpha_law import Law
from sampling import cartan_noise
from physical import PhysicalModel
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from direct_wzw_progress import progress_run


def residual(c,widths):return np.einsum('apzj,jm->apzm',c[...,1:],np.asarray(widths)[None,:]**-np.arange(1,c.shape[-1])[:,None])
def error(r):return np.sqrt(np.sum(abs(r)**2,axis=(1,2))/(2*r.shape[1]*r.shape[2]))
def savefig(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=190,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def jsonable(z):
    if isinstance(z,np.ndarray):return z.tolist()
    if isinstance(z,np.generic):return z.item()
    raise TypeError(type(z).__name__)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args()
    here=Path(__file__).resolve().parent;out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    d=np.load(here/'results/maps_symbolic/coefficients.npz');old=np.load(here/'results/maps_v1/coefficients.npz')
    fine=np.load(here/'results/refined_grid/coefficients.npz');fmeta=json.loads((here/'results/refined_grid/results.json').read_text(encoding='utf-8'))
    secondary=np.load(here/'results/secondary_v1/arrays.npz');alpha=d['alphas'];widths=d['widths'];ix0=int(np.argmin(abs(alpha)))
    summary={'models':{},'degrees':{},'quadrature':{},'scope':'Exact combinatorics; numerical finite coefficient integrals. Grid minima are numerical, not global optimality theorems.'};plotdata={}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    with progress_run('WZW alpha numerical report','Coefficient catalogues, precision checks and figures') as run:
        summary['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Compare physical banks',total=2,unit='models') as task:
            for name in ['A','B']:
                c=d['main_'+name];r=residual(c[:,:13],widths);E=error(r);fc=fine['main_'+name][:,:13];fr=residual(fc,widths);FE=error(fr)
                selected=np.argmin(FE,axis=0);stars=fine['alphas'][selected];minerr=FE[selected,np.arange(len(widths))]
                floor=error(residual((c-old['main_'+name])[:,:13],widths))
                baseline=PhysicalModel.load(here.parent/'results/probes_main',name).evaluate();truth=(baseline[:52]+1j*baseline[52:]).reshape(13,4)
                cutoff=c[ix0,:13,:,0]-truth;cutoff2=float(np.sum(abs(cutoff)**2)/104)
                cross=2*np.real(np.einsum('p z,a p z m->a m',cutoff.conj(),r))/104
                cft2=E*E+cutoff2+cross
                localfloor=np.array([floor[np.argmin(abs(alpha-a)),i] for i,a in enumerate(stars)])
                near=FE<=1.05*minerr+localfloor
                nearlo=np.array([fine['alphas'][near[:,i]].min() for i in range(len(widths))]);nearhi=np.array([fine['alphas'][near[:,i]].max() for i in range(len(widths))])
                row={'widths':widths,'alpha_star':stars,'E_zero':E[ix0],'E_selected':minerr,'bias_reduction':E[ix0]/minerr,
                     'near_optimal_lower':nearlo,'near_optimal_upper':nearhi,'cutoff_error':np.sqrt(cutoff2),'heldout':{},'tolerance_widths':{}}
                for setting in ['main','validation','undamped']:
                    cc=fine[setting+'_'+name+'_fresh'][:,:16];va=fine['validation_alphas'];rr=residual(cc,widths);ee=error(rr)
                    selectedv=np.array([np.argmin(abs(va-a)) for a in stars]);zero=int(np.argmin(abs(va)))
                    row['heldout'][setting]={'E_zero':ee[zero],'E_selected':ee[selectedv,np.arange(len(widths))],
                        'worst_zero':np.max(abs(rr[zero]),axis=(0,1)),
                        'worst_selected':np.array([np.max(abs(rr[selectedv[i],...,i])) for i in range(len(widths))])}
                extended=2.**np.arange(25);xe=error(residual(fc,extended));zero=int(np.argmin(abs(fine['alphas'])))
                for tolerance in [.1,.03,.01,.003,.001]:
                    def first(v):
                        ids=np.where(v<=tolerance)[0];return int(extended[ids[0]]) if len(ids) else None
                    row['tolerance_widths'][str(tolerance)]={'alpha_zero':first(xe[zero]),'optimized_grid':first(np.min(xe,axis=0))}
                # The alpha-zero slope is evaluated symmetrically on the exact coarse coefficient grid.
                row['alpha_zero_objective_slope_at_8192']=(E[ix0+1,13]**2-E[ix0-1,13]**2)/(alpha[ix0+1]-alpha[ix0-1])
                row['leading_norm_zero']=float(np.sqrt(np.sum(abs(c[ix0,:13,:,1])**2)/104))
                leading=np.sqrt(np.sum(abs(fc[...,1])**2,axis=(1,2))/104);row['leading_norm_min']=float(leading.min());row['leading_alpha']=float(fine['alphas'][np.argmin(leading)])
                summary['models'][name]=row;summary['degrees'][name]=[]
                for i,pat in enumerate(PATTERNS+[('connected',0,0,2,2),('connected',2,2,2,2)]):
                    values=c[:,i];ab=d['main_'+name+'_absolute'][:,i]
                    magnitude=np.max(abs(values),axis=(0,1));rounding=np.max(ab,axis=(0,1))*np.finfo(float).eps*300
                    degree=max(np.where(magnitude>np.maximum(1e-10,rounding))[0],default=0)
                    exact=json.loads((here/'results/exact_readout/results.json').read_text(encoding='utf-8'))[name]['correlators']
                    exactpowers=next((x['powers'] for x in exact if tuple(x['pattern'])==pat),[0,1,2,3])
                    degree=max(exactpowers,default=0)
                    summary['degrees'][name].append({'pattern':pat,'exact_powers':exactpowers,'resolved_degree':int(degree),'max_coefficient_magnitudes':magnitude,'rounding_estimate':rounding})
                for key in [k for k in d.files if k.endswith('_'+name) or k.endswith('_'+name+'_fresh')]:
                    q=abs(d[key]-old[key]);summary['quadrature'][key]={'max_abs_over_1_plus_abs':float(np.max(q/(1+abs(d[key]))))}
                plotdata[name+'_E']=E;plotdata[name+'_E_CFT']=np.sqrt(np.maximum(cft2,0));plotdata[name+'_cutoff_cross_term']=cross
                plotdata[name+'_rounding_quadrature_floor']=floor;plotdata[name+'_selected']=stars
                plotdata[name+'_sector_errors']=np.stack([error(residual(c[:,ids],widths)) for ids in [[0,1,2,3,4],[5,6],[7,8,9],[10],[12],[13,14]]])
                task.advance()
        with run.task('Scientific figures',total=8,unit='figures') as task:
            fig,axes=plt.subplots(1,2,figsize=(11.2,4.7),sharey=True,layout='constrained')
            for ax,name in zip(axes,['A','B']):
                E=plotdata[name+'_E'];row=summary['models'][name]
                im=ax.pcolormesh(np.log2(widths),alpha,np.log10(E),shading='nearest',vmin=-5,vmax=12,cmap='viridis',rasterized=True)
                ax.plot(np.log2(widths),row['alpha_star'],color='white',lw=1.8,label='Minimum on refined grid')
                ax.fill_between(np.log2(widths),row['near_optimal_lower'],row['near_optimal_upper'],color='white',alpha=.25,label='Within 5% + numerical floor')
                ax.axhline(0,color='tomato',ls='--',lw=1,label='Alpha zero')
                ward=secondary[name+'_ward'][0,:,1];wc=abs(ward[:,1:]@(widths[None,:]**-np.arange(1,8)[:,None]))
                ax.contour(np.log2(widths),alpha,wc,levels=[.01],colors='magenta',linewidths=.8)
                cs=ax.contour(np.log2(widths),alpha,np.log10(E),levels=[-3,-2,-1],colors='white',linewidths=.65);ax.clabel(cs,fmt=lambda x:f'{10**x:g}')
                # Draw cells are validation locations, not uncertainty bars on the analytic map.
                ax.scatter([0,1,8,8],[0,1.05,0,1.05],s=24,facecolors='none',edgecolors='red',label='Raw-draw checks (often unresolved)')
                ax.set(title='A: direct' if name=='A' else 'B: full parent / coset',xlabel='log2(width m)',xlim=(0,16))
            axes[0].set_ylabel('alpha');axes[1].legend(loc='lower right',fontsize=7)
            fig.colorbar(im,ax=axes,label='log10 finite-width RMS bias',extend='both');savefig(fig,out,'width_alpha');task.advance()
            fig,ax=plt.subplots(figsize=(6.7,4.5),layout='constrained');ratio=np.log10(plotdata['B_E']/plotdata['A_E'])
            im=ax.pcolormesh(np.log2(widths),alpha,ratio,cmap='coolwarm',vmin=-2,vmax=2,shading='nearest',rasterized=True)
            ax.contour(np.log2(widths),alpha,ratio,levels=[0],colors='black',linewidths=.8)
            ax.set(xlabel='log2(width m)',ylabel='alpha',title='Equal width: log10(parent bias / direct bias)');fig.colorbar(im,ax=ax,extend='both');savefig(fig,out,'dominance');task.advance()
            fig,axes=plt.subplots(2,4,figsize=(14,7),sharex=True,sharey=True,layout='constrained')
            for i,name in enumerate(['A','B']):
                for j,sector in enumerate([1,5,3,4]):
                    E=plotdata[name+'_sector_errors'][sector];im=axes[i,j].pcolormesh(np.log2(widths),alpha,np.log10(np.maximum(E,1e-16)),vmin=-5,vmax=12,shading='nearest',rasterized=True)
                    axes[i,j].set_title(name+': '+['mixed JJJ','connected JJJJ','TT','TJJ'][j]);axes[i,j].axhline(0,color='tomato',ls='--',lw=.8)
                    axes[i,j].set_xlabel('log2(m)');axes[i,j].set_ylabel('alpha')
            fig.colorbar(im,ax=axes.ravel().tolist(),label='log10 sector RMS bias',extend='both');savefig(fig,out,'sectors');task.advance()
            fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
            for ax,name in zip(axes,['A','B']):
                row=summary['models'][name]
                for vals,label in [(row['E_zero'],'alpha=0'),(row['E_selected'],'selected alpha')]:ax.plot(widths,widths*np.asarray(vals),'-o',ms=3,label=label)
                ax.set(xscale='log',yscale='log',xlabel='width m',ylabel='m times RMS bias',title=name);ax.legend()
            savefig(fig,out,'leading_scaling');task.advance()
            fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
            for ax,name in zip(axes,['A','B']):
                for setting,color in zip(['main','validation','undamped'],['C0','C1','C2']):
                    h=summary['models'][name]['heldout'][setting];ax.plot(widths,np.array(h['E_zero'])/h['E_selected'],label=setting,color=color)
                ax.axhline(1,color='black',ls=':');ax.set(xscale='log',yscale='log',xlabel='width m',ylabel='held-out bias reduction',title=name);ax.legend()
            savefig(fig,out,'heldout');task.advance()
            fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
            for ax,name in zip(axes,['A','B']):
                w=secondary[name+'_ward'][0];change=np.einsum('asj,jm->asm',w[...,1:],widths[None,:]**-np.arange(1,8)[:,None])
                for sector,label in enumerate(['JJJ Ward change','TJJ Ward change']):
                    ax.plot(alpha,abs(change[:,sector,13]),label=label)
                ax.axvline(summary['models'][name]['alpha_star'][13],color='black',ls=':',label='bank choice');ax.set(yscale='log',xlabel='alpha',ylabel='absolute scaled change at m=8192',title=name);ax.legend(fontsize=8)
            savefig(fig,out,'ward_changes');task.advance()
            fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
            noise_alpha=np.linspace(-.7,1.5,111);z,w=POSITIONS[0][:2];noise={};m=8192;S=2048
            for ax,name in zip(axes,['A','B']):
                g=1 if name=='A' else 9;bias=[];variance=[]
                for a in noise_alpha:
                    n=cartan_noise(Law(),a,m,z,w);n0=cartan_noise(Law(),a,10**15,z,w)
                    bias.append(abs(g*(n['mean_ghost']-n0['mean_ghost']))**2/2);variance.append(g*n['variance_complex']/2/S)
                bias=np.array(bias);variance=np.array(variance);noise[name]={'bias_alpha':float(noise_alpha[np.argmin(bias)]),'MSE_alpha':float(noise_alpha[np.argmin(bias+variance)]),'variance_alpha':float(noise_alpha[np.argmin(variance)])}
                for vals,label in [(bias,'bias squared'),(variance,'sampling variance / S'),(bias+variance,'MSE')]:ax.plot(noise_alpha,vals,label=label)
                ax.set(yscale='log',xlabel='alpha',ylabel='Cartan conditional-estimator error squared',title=f'{name}: m={m}, S={S}');ax.legend(fontsize=8)
            summary['conditional_noise_optima']=noise;savefig(fig,out,'bias_noise');task.advance()
            fig,ax=plt.subplots(figsize=(6.7,4.5),layout='constrained')
            for name,count in [('A',2),('B',20)]:
                row=summary['models'][name];ax.plot(count*widths,row['E_selected'],label=f'{name}: selected alpha');ax.plot(count*widths,row['E_zero'],'--',label=f'{name}: alpha=0')
            ax.set(xscale='log',yscale='log',xlabel='total generated features across all pools',ylabel='finite-width RMS bias',title='Resource comparison: all physical sectors retained');ax.legend();savefig(fig,out,'feature_budget');task.advance()
        # Human-readable coefficient recipes keep every nonzero coefficient from the fixed polynomials.
        with (here/'results/maps_v1/expressions.pkl').open('rb') as f:expressions=pickle.load(f)
        catalogue={name:[{'pattern':pat,'products':[{'coefficient':[v.real,v.imag],'independent_pool_moments':pools} for pools,v in expr.items()]} for pat,expr in expression.items()] for name,expression in expressions.items()}
        (out/'coefficient_recipes.json').write_text(json.dumps(catalogue,indent=2)+'\n',encoding='utf-8')
        plotdata.update(alphas=alpha,widths=widths);np.savez_compressed(out/'plot_data.npz',**plotdata)
    summary['relay_flush_ok']=run.flush_ok
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=jsonable)+'\n',encoding='utf-8')


if __name__=='__main__':main()
