"""Plot the saved independent prior-reproduction evidence; no fitting occurs here."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
folder=ROOT/'output'/'direct_wzw_followup'
evidence=json.loads((folder/'prior_reproduction.json').read_text())
free=evidence['free_tangent_control']
coeff=np.array([complex(v['real'],v['imag']) for v in free['effective_quartic_coefficient']])
long=next(row for row in evidence['runs'] if row['folder']=='su2_long')
fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
x=np.arange(len(coeff))
axes[0].plot(x,coeff.real,'o-',label='real part')
axes[0].plot(x,coeff.imag,'s--',label='imaginary part')
axes[0].axhline(0,color='.6',lw=.6)
axes[0].set_xticks(x,['(1,0)','(0,1)','(1,1)','(2,0)','(0,2)','(2,1)','(1,2)','(2,2)'],rotation=55)
axes[0].set(xlabel='lattice displacement',ylabel=r'$2z^4\langle TT\rangle_{\rm conn}$',title='Exact finite Gaussian control, n=4')
axes[0].legend(frameon=False,fontsize=8)
fits=long['fits']
axes[1].errorbar([0,1],[r['coefficient'] for r in fits],yerr=[r['error'] for r in fits],fmt='o',capsize=4)
axes[1].set_xticks([0,1],[f"block={r['block_size']}\nrank={r['covariance_rank']}" for r in fits])
axes[1].set(xlim=(-.5,1.5),ylim=(.3,.9),ylabel='bare quartic fit coefficient',title='Same interacting samples, different blocks')
for x0,r in enumerate(fits):
    axes[1].annotate(f"chi-squared / dof = {r['reduced_chi2']:.1f}",(x0,r['coefficient']),xytext=(0,13),textcoords='offset points',ha='center',fontsize=8)
for r in fits:
    eig=np.array(r['eigenvalues'])
    axes[2].semilogy(np.arange(1,17),np.maximum(eig/eig[-1],1e-18),'o-',label=f"block={r['block_size']}")
axes[2].axhline(1e-8,color='k',ls=':',label='old inverse cutoff')
axes[2].set(xlabel='covariance eigenvalue index',ylabel='eigenvalue / largest eigenvalue',title='Covariance spectrum (zero at floor)')
axes[2].legend(frameon=False,fontsize=8)
fig.suptitle('Diagnosis of the prior planar fit: finite-regulator diagnostic coefficients',fontsize=12)
for extension in ('png','pdf'):
    fig.savefig(folder/f'prior_failure_diagnosis.{extension}',dpi=170)
plt.close(fig)
print(folder/'prior_failure_diagnosis.png')
