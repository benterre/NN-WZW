"""Publication figure from saved results only; no fit, score regeneration or CI.
Top panels separate learned approximation of actual native finite-L observables
from their physical discrepancy with full KZ. Bottom panels retain every family.
"""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,FixedLocator

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
SOURCE=ROOT/'ensemble_learning/RESULTS.json'
data=json.loads(SOURCE.read_text())
protocol=data['protocol'];widths=protocol['target_widths'];focus=131072
directions=['A_to_B','B_to_A']
titles=[r'$SU(2)_3\rightarrow SU(3)_2$',r'$SU(3)_2\rightarrow SU(2)_3$']
colors=['#0072B2','#D55E00']

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
 'axes.labelsize':9,'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,
 'legend.fontsize':8,'svg.fonttype':'none','axes.linewidth':.7})
fig,axes=plt.subplots(2,2,figsize=(9.6,7.6),gridspec_kw={'height_ratios':[1.15,1.]})
ax_native,ax_physical=axes[0]
record_points=[]
for direction,title,color in zip(directions,titles,colors):
    families=[r for r in data['results'] if r['direction']==direction]
    nmeans=[];pmeans=[]
    for L in widths:
        rr=[next(x for x in family['rows'] if x['L']==L) for family in families]
        n=np.array([r['native_full_ensemble_target_RRMS'] for r in rr])*100
        p=np.array([r['actual_native_to_full_KZ_RRMS'] for r in rr])*100
        nmeans.append(float(n.mean()));pmeans.append(float(p.mean()))
        jitter=np.exp(np.linspace(-.09,.09,len(rr)))
        ax_native.scatter(L*jitter,n,s=13,color=color,alpha=.38,edgecolors='none',zorder=2)
        ax_physical.scatter(L*jitter,p,s=13,color=color,alpha=.38,edgecolors='none',zorder=2)
        record_points.append({'direction':direction,'L':L,'native_prediction_percent':n.tolist(),
                              'actual_native_vs_KZ_percent':p.tolist()})
    ax_native.plot(widths,nmeans,'o-',lw=1.45,ms=4,color=color,label=title,zorder=3)
    ax_physical.plot(widths,pmeans,'o-',lw=1.45,ms=4,color=color,label=title,zorder=3)

def width_axis(ax):
    ax.set_xscale('log',base=2)
    ax.set_xlim(2.8,3.1e6)
    ax.set_xticks(widths,[r'$2^{%d}$'%int(np.log2(L)) for L in widths])
    ax.tick_params(axis='x',length=3)
    ax.set_xlabel('Target neural width $L$ (logarithmic scale)')
    ax.grid(axis='y',color='#e0e0e0',linewidth=.6)
    for s in ['top','right']:ax.spines[s].set_visible(False)

for ax in [ax_native,ax_physical]:width_axis(ax)
ax_native.set_title('(a) Learning the actual finite-width observable',loc='left',fontweight='bold')
ax_native.set_ylabel('Prediction / native target RRMS (%)')
ax_native.set_ylim(0,.95)
ax_native.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:.1f}'))
ax_native.legend(loc='upper right',frameon=False)
ax_native.text(.04,.05,'Source width fixed at $2^{17}$\n64 source observations; 0 target observations',
               transform=ax_native.transAxes,fontsize=8,color='#333333',va='bottom')

ax_physical.set_title('(b) Physical accuracy is a separate question',loc='left',fontweight='bold')
ax_physical.set_yscale('log')
ax_physical.set_ylim(1.,1.2e5)
ax_physical.set_ylabel('Actual native target / full KZ RRMS (%)\n(logarithmic scale)')
ax_physical.set_yticks([1,10,100,1000,10000,100000],['1','10','100','1,000','10,000','100,000'])
ax_physical.axhline(5,color='#888888',lw=.8,ls='--',zorder=1)
ax_physical.annotate('5% reference level',xy=(4.2,5),xytext=(0,5),textcoords='offset points',
                    fontsize=7,color='#666666',va='bottom')
ax_physical.text(.98,.96,'All low-width failures retained',transform=ax_physical.transAxes,
                 fontsize=8,color='#444444',ha='right',va='top')

methods=[('native_full_ensemble_target_RRMS','Transfer vs native target', '#0072B2'),
         ('prediction_to_full_KZ_RRMS','Transfer vs full KZ', '#009E73'),
         ('equal_total_target_NN_RRMS','Target-trained NN vs native', '#666666')]
lower_values=[]
for ax,direction,title,panel in zip(axes[1],directions,titles,['c','d']):
    families=[r for r in data['results'] if r['direction']==direction]
    means=[]
    for j,(key,label,color) in enumerate(methods):
        vals=np.array([next(row for row in family['rows'] if row['L']==focus)[key]
                       for family in families])*100
        ax.scatter(vals,j+np.linspace(-.14,.14,len(vals)),s=25,color=color,alpha=.72,zorder=3)
        ax.scatter([vals.mean()],[j],s=34,color='black',marker='D',zorder=4)
        ax.annotate(f'{vals.mean():.3f}%',(vals.mean(),j),xytext=(0,10),textcoords='offset points',
                    fontsize=8,ha='center',va='bottom')
        lower_values.extend(vals.tolist())
    ax.set_yticks(range(3),[x[1] for x in methods],fontsize=8)
    ax.set_ylim(2.48,-.55)
    ax.set_title(f'({panel}) '+title+r', $L=2^{17}$',loc='left',fontweight='bold')
    ax.set_xlabel('Held-out RRMS (%)')
    ax.grid(axis='x',color='#e0e0e0',linewidth=.6)
    for s in ['top','right']:ax.spines[s].set_visible(False)
    ax.tick_params(axis='y',length=0)
upper=max(lower_values)*1.12
for ax in axes[1]:
    ax.set_xlim(0,upper)
    ax.xaxis.set_major_locator(FixedLocator(np.arange(0,np.ceil(upper)+1)))

fig.suptitle('Learning unknown preparations through finite-neural charged probe pairs',
             fontsize=13,fontweight='bold',y=.985)
fig.text(.5,.016,
 'Lines: five-family means; dots: every frozen family; diamonds: means. No confidence intervals are inferred.\n'
 'Transfer uses 64 source / 0 target preparation observations; target-trained comparator uses 0 source / 64 target.\n'
 'Public basis-response computation is charged separately. Finite-grade angular sewing is not an all-grade point-correlator identity.',
 ha='center',va='bottom',fontsize=8,color='#333333')
fig.subplots_adjust(left=.19,right=.985,top=.915,bottom=.15,hspace=.56,wspace=.65)
png=OUT/'finite_neural_ensemble_learning.png';svg=OUT/'finite_neural_ensemble_learning.svg'
fig.savefig(png,dpi=260,bbox_inches='tight')
fig.savefig(svg,bbox_inches='tight')

caption='''Actual finite-neural preparation learning and physical reference accuracy.
(a) Prediction error against the actual full two-stage finite-width neural target,
with source width fixed at131072 and target width varied over every frozen value.
(b) Error of that actual native target against full KZ transport. The logarithmic
vertical axis retains the catastrophic low-width physical errors; learning the
native observable accurately does not make that observable an accurate CFT block.
The5%line is a visual reference, not a claim that every family meets it.
(c,d) At target width131072, individual-family errors compare transferred neural
prediction against its native target, the same prediction against full KZ, and
an equal-total target-trained neural predictor against its native target. These
are deliberately different estimands and are named explicitly. Every frozen
family is shown; blackdiamonds are means. No confidence interval or population
significance is inferred from the five families.

Primary transfer consumes48scalar source fitting observations plus16source
validation observations, and zero target preparation observations. The target-
trained comparator instead consumes64target observations. Response operators for
unit preparations are computed from the public field law on both sides, so
zero target observations is not zero target-side basis computation. Exact source
least-squares recovers the noiseless preparation family essentially exactly;
no neural superiority, universal acquisition advantage or runtime saving is
claimed. The figures concern conditionally Wick-ordered finite-grade charged
angular-mode polynomials averaged over the original frequency law, with supplied
grade-evolution weights. They do not establish an all-grade bare-point WZW block
identity. Lower-width failures and all prescribed families are retained.

Source: ensemble_learning/RESULTS.json. The calculation and plotted points are
fully determined by saved results; no training or scoring files were changed.
'''
(OUT/'caption.txt').write_text(caption)
(OUT/'PLOT_PROVENANCE.json').write_text(json.dumps({'source':str(SOURCE),
 'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'target_widths':widths,
 'fixed_source_width':protocol['source_width'],'focus_target_width':focus,
 'all_families_retained':True,'no_confidence_intervals':True,'point_data':record_points,
 'outputs':[png.name,svg.name]},indent=2)+'\n')
print(png)
