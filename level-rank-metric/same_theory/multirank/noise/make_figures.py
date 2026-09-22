"""Standalone scientific figures from frozen saved numerical evidence."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160})
r=json.loads((HERE/'results/production_v2/results.json').read_text(encoding='utf-8'))
d=np.load(HERE/'results/production_v2/cartan_covariance.npz')

fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
for name,style in [('A','-'),('B','--')]:
    trace=np.trace(d[name+'_cov'],axis1=2,axis2=3)/104
    for a,alpha in enumerate(d['alphas'][:3]):
        axes[0].plot(d['widths'][:-1],trace[a,:-1]/trace[a,-1],style,marker='o',ms=3,label=f'{name}, α={alpha:g}')
    axes[1].loglog(d['widths'][:-1],trace[3,:-1],style,marker='o',label=f'{name}, α=2')
    axes[1].axhline(trace[0,-1],color='grey',ls=style,lw=1)
axes[0].set(xscale='log',xlabel='Width per pool',ylabel='Cartan trace / Gaussian-limit trace',title='Ordinary α changes do not remove the raw noise floor')
axes[1].set(xlabel='Width per pool',ylabel='Cartan trace / 104',title='α=2: exact raw variance, including rare events')
axes[0].legend(ncol=2,fontsize=8);axes[1].legend(fontsize=8)
for ext in ['png','pdf']:fig.savefig(OUT/f'raw_noise_floor.{ext}')
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
for width,marker in [(2048,'s'),(8192,'o')]:
    rows=[x for x in r['alpha_two_tail'] if x['width']==width]
    axes[0].semilogx([x['at_least_one_band_feature_probability'] for x in rows],
                    [100*x['centered_second_moment_fraction_on_band_event'] for x in rows],marker+'-',label=f'm={width}')
    for x in rows[:2]:axes[0].annotate(f"p<{x['band'][1]:g}",(x['at_least_one_band_feature_probability'],100*x['centered_second_moment_fraction_on_band_event']),fontsize=8,xytext=(4,-12),textcoords='offset points')
raw=json.loads((HERE/'results/raw_matrices_v1/results.json').read_text(encoding='utf-8'))['records']
labels=[f"{x['model']} α={x['alpha']:g}" for x in raw]
axes[1].bar(labels,[x['Cartan_empirical_over_exact_trace'] for x in raw],color=['#4788b8','#cc6655']*2)
axes[1].axhline(1,color='black',lw=1,ls='--')
axes[0].set(xlabel='Probability a network contains a band feature',ylabel='Percentage of centered second moment',ylim=(94,100.4),title='B: rare infrared events dominate α=2 noise')
axes[1].set(yscale='log',ylabel='Empirical / exact Cartan trace',title='Fresh 4,096-network batches');axes[0].legend()
for ext in ['png','pdf']:fig.savefig(OUT/f'tail_coverage.{ext}')
plt.close(fig)

design=json.loads((HERE/'results/design_refined_v1/results.json').read_text(encoding='utf-8'))
fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
for name in ['A','B']:
    rows=[x for x in design['records'] if x['model']==name]
    axes[0].loglog([x['total_features'] for x in rows],[np.sqrt(x['MSE']) for x in rows],'o-',label=name)
    axes[1].semilogx([x['total_features'] for x in rows],[x['alpha_numerical'] for x in rows],'o-',label=name)
axes[0].set(xlabel='Total generated features',ylabel='Restricted physical RMS error',title='Exact raw-Cartan MSE: refined integer-width designs')
axes[1].set(xlabel='Total generated features',ylabel='Refined numerical α',title='Raw-MSE selection depends on work budget')
axes[0].legend();axes[1].legend()
for ext in ['png','pdf']:fig.savefig(OUT/f'raw_cartan_design.{ext}')
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(9,4.2),layout='constrained')
for ax,name in zip(axes,['A','B']):
    cov=d[name+'_cov'][1,3];sd=np.sqrt(np.diag(cov));cor=cov/sd[:,None]/sd[None,:]
    im=ax.imshow(cor,vmin=-1,vmax=1,cmap='coolwarm');ax.set(title=f'{name}: exact raw Cartan correlation',xlabel='Realified component',ylabel='Realified component')
fig.colorbar(im,ax=axes,shrink=.8,label='Correlation')
for ext in ['png','pdf']:fig.savefig(OUT/f'cartan_full_principal_covariance.{ext}')
plt.close(fig)


reg=json.loads((HERE/'results/regulator_noise_v4/results.json').read_text(encoding='utf-8'))
fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
eps=np.array([r['epsilon'] for r in reg['rows']])
for name,style in [('A','-'),('B','--')]:
    axes[0].loglog(eps,[r[name]['raw_gaussian_variance'] for r in reg['rows']],style,marker='o',label=name)
    for j in [1,2,3]:
        axes[1].semilogx(eps,[r[name]['scaled_coefficients_over_predicted_limits'][j] for r in reg['rows']],style,marker='o',ms=3,label=f'{name}: coefficient {j}')
axes[0].set(xlabel='Momentum damping ε',ylabel='Raw Gaussian Cartan variance',title='The raw noise floor diverges as ε⁻⁴')
axes[1].axhline(1,color='grey',lw=1)
axes[1].set(xlabel='Momentum damping ε',ylabel='Exact coefficient / asymptotic coefficient',title='Finite-width variance has three distinct scales')
axes[0].invert_xaxis();axes[1].invert_xaxis();axes[0].legend();axes[1].legend(ncol=2,fontsize=8)
for ext in ['png','pdf']:fig.savefig(OUT/f'regulator_raw_variance.{ext}')
plt.close(fig)
