"""Regenerate continuation diagnostics from saved arrays, with source hashes.

No benchmark amplitude is read. The figure compares sampler efficiency, exact
finite versus continuum-current Ward probes, paired estimators, and the frozen
Gaussian origin-averaging remedy. It certifies no interacting central charge.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from direct_wzw_statistics import autocorrelation_ess

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'/'direct_wzw_followup'
BASE=ROOT/'output'/'direct_wzw'
SOURCES={}

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def load(path,keys):
    path=Path(path)
    SOURCES[str(path.relative_to(ROOT))]=digest(path)
    with np.load(path,allow_pickle=False) as archive:
        return {key:np.array(archive[key],copy=True) for key in keys}

def encode(x):
    if isinstance(x,np.ndarray): return encode(x.tolist())
    if isinstance(x,np.generic): return encode(x.item())
    if isinstance(x,complex): return {'real':x.real,'imag':x.imag}
    if isinstance(x,dict): return {k:encode(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [encode(v) for v in x]
    return x

def ratio(values,phase,block=32):
    full=np.sum(values*phase)/phase.sum()
    reps=[]
    for chain in range(phase.shape[0]):
        for start in range(0,phase.shape[1],block):
            keep=np.ones(phase.shape,bool); keep[chain,start:start+block]=False
            reps.append(np.sum(values[keep]*phase[keep])/np.sum(phase[keep]))
    reps=np.array(reps); packed=np.column_stack((reps.real,reps.imag))
    packed-=packed.mean(axis=0)
    covariance=(len(reps)-1)/len(reps)*packed.T@packed
    return {'estimate':full,'covariance':covariance,'standard_error':np.sqrt(np.diag(covariance))}

def fit(z,values):
    predictor=1/(2*z**4)
    return values@predictor.conj()/np.vdot(predictor,predictor)

def coef_stats(data):
    value=fit(data['z'],data['connected']); reps=fit(data['z'],data['replicas'])
    packed=np.column_stack((reps.real,reps.imag)); packed-=packed.mean(axis=0)
    covariance=(len(reps)-1)/len(reps)*packed.T@packed
    return value,reps,covariance

pilot=OUT/'su2_hmc_pilot_k32_n8'
validation=OUT/'su2_hmc_validation_k32_n8'
rawruns=[load(folder/'samples.npz',('kinetic','phase')) for folder in (pilot,validation)]
efficiency=[{**autocorrelation_ess(raw['kinetic']),'retained':raw['kinetic'].size} for raw in rawruns]
ward_arrays=load(validation/'ward_samples.npz',tuple(f'{p}_{v}_ward_numerator' for p in ('broad','local') for v in ('haar','current')))
ward={name:ratio(values,rawruns[1]['phase']) for name,values in ward_arrays.items()}
fits={name:coef_stats(load(validation/'stein_analysis'/f'{name}_block32.npz',('z','connected','replicas'))) for name in ('raw','improved')}
reps_difference=fits['improved'][1]-fits['raw'][1]
centre=np.column_stack((reps_difference.real,reps_difference.imag)); centre-=centre.mean(axis=0)
difference_cov=(len(centre)-1)/len(centre)*centre.T@centre
paired={'improved_minus_raw':fits['improved'][0]-fits['raw'][0],'covariance':difference_cov,
        'standard_error':np.sqrt(np.diag(difference_cov))}
variance_ratio=float(fits['raw'][2][0,0]/fits['improved'][2][0,0])
sparse={n:load(BASE/'planar_metric_control_v3'/f'n{n}_L8.npz',('z','connected_tt','eligible')) for n in (24,36,48)}
common=np.logical_and.reduce([data['eligible'] for data in sparse.values()])
sparse_coeff={n:fit(data['z'][common],data['connected_tt'][common]) for n,data in sparse.items()}
dense={n:load(BASE/'planar_origin_control_v4'/f'n{n}_L8.npz',('z','connected_tt','angle_means')) for n in (24,32,36,48)}
dense_coeff={n:fit(data['z'],data['connected_tt']) for n,data in dense.items()}
spread={n:float(np.max(abs(data['angle_means']-data['angle_means'].mean()))/abs(data['angle_means'].mean())) for n,data in dense.items()}

plt.rcParams.update({'font.family':'serif','font.size':10})
fig,axes=plt.subplots(2,2,figsize=(11.5,7.3),layout='constrained')
ax=axes[0,0]
fractions=[row['ess']/row['retained'] for row in efficiency]
ax.bar([0,1],fractions,color=['.65','C0'],width=.55)
ax.set_xticks([0,1],['pilot, 1,024 states','capped HMC, 8,192 states'])
ax.set(ylim=(0,.77),ylabel='kinetic ESS / retained states',title='Sampler efficiency at the same regulator')
for i,row in enumerate(efficiency):
    ax.text(i,fractions[i]+.025,f"ESS = {row['ess']:.0f}\n$\\tau_{{int}}$ = {row['tau_int']:.2f}",ha='center',va='bottom',fontsize=9)
ax=axes[0,1]
for shift,kind,label,marker in ((-.10,'haar','exact finite Haar variation','o'),(.10,'current','continuum-current prediction','s')):
    rows=[ward[f'{profile}_{kind}_ward_numerator'] for profile in ('broad','local')]
    ax.errorbar(np.arange(2)+shift,[row['estimate'].real for row in rows],
                yerr=[row['standard_error'][0] for row in rows],fmt=marker,capsize=4,label=label)
ax.axhline(0,color='.4',ls='--',lw=1)
ax.set_xticks([0,1],['broad profile','local profile'])
ax.set(xlim=(-.45,1.45),ylim=(-.027,.115),ylabel='real Ward residual',title='Independent validation: two different identities')
ax.legend(frameon=False,fontsize=8,loc='upper left')
ax=axes[1,0]
for index,name,label in ((0,'raw','raw'),(1,'improved','full-score control')):
    mean,reps,cov=fits[name]
    ax.errorbar(index,mean.real,yerr=np.sqrt(cov[0,0]),fmt='o',capsize=5)
ax.set_xticks([0,1],['raw estimator','full-score control'])
ax.set(xlim=(-.55,1.55),ylim=(.0258,.0340),ylabel='coarse pole diagnostic',title='Paired estimators on the same 8,192 states')
ax.text(.5,.0332,f'real variance reduction: {variance_ratio:.1f} times',ha='center',fontsize=9)
ax.text(.5,.02625,'No geometrically eligible planar pairs',ha='center',fontsize=9)
ax=axes[1,1]
ax.plot(list(sparse_coeff),[c.real for c in sparse_coeff.values()],'o--',label='five physical centres')
ax.plot(list(dense_coeff),[c.real for c in dense_coeff.values()],'s-',label='25 physical centres')
ax.plot(32,dense_coeff[32].real,'*',markersize=13,color='C3',label='held-out mesh')
ax.set(xlabel='mesh n, at L=8',ylabel='Gaussian metric pole diagnostic',title='Fixed physical separation r=1.5')
ax.set_xticks([24,32,36,48]); ax.set_ylim(2.85,3.14)
ax.legend(frameon=False,fontsize=8,loc='lower right')
ax.text(.03,.92,'n=24 angular gate still fails (11.39%)',transform=ax.transAxes,fontsize=8,va='top')
for ax in axes.ravel(): ax.grid(alpha=.18,axis='y'); ax.set_axisbelow(True)
fig.suptitle('Direct NN-WZW continuation: measured repairs and remaining defects',fontsize=13)
for suffix in ('png','pdf'): fig.savefig(OUT/f'continuation_diagnostics.{suffix}',dpi=180)
fig.savefig(OUT/'continuation_diagnostics_preview.png',dpi=95)
plt.close(fig)
record={'generated_utc':datetime.now(timezone.utc).isoformat(),'script_sha256':digest(Path(__file__)),
        'source_files_sha256':SOURCES,'scope':'Raw-sourced fixed-regulator diagnostics, no accepted interacting central charge.',
        'efficiency':efficiency,'ward':ward,'paired_estimator_comparison':paired,
        'real_variance_ratio':variance_ratio,'sparse_common_window_coefficients':sparse_coeff,
        'origin_average_coefficients':dense_coeff,'origin_average_angular_spread':spread,
        'held_out_mesh':32,'block_size':32}
(OUT/'continuation_figure_data.json').write_text(json.dumps(encode(record),indent=2)+'\n')
print(json.dumps(encode({'figure':str(OUT/'continuation_diagnostics.png'),'paired':paired,'variance_ratio':variance_ratio}),indent=2))
