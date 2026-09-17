"""Generate static scientific figures from saved AG6 review results."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True)
    ap.add_argument('--followup',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    exact=json.loads((args.results/'exact.json').read_text())
    samples=json.loads((args.results/'sampling.json').read_text())
    laws=json.loads((args.results/'laws.json').read_text())
    learning=json.loads((args.results/'learning.json').read_text())
    reg=json.loads((args.followup/'regression.json').read_text())
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.tight_layout();fig.savefig(args.out/(name+'.png'),dpi=180)
        fig.savefig(args.out/(name+'.pdf'));plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,3.7))
    for i,r in enumerate(samples):
        ax[0].errorbar(i,r['beta']['mean'][0],yerr=1.96*r['beta']['se_real'],fmt='o',color='#176b87')
        ax[0].plot(i,r['beta']['target'],'_',ms=17,color='#b6463b')
    ax[0].set_xticks(range(4),['N2 K3\nseed 1','N2 K3\nseed 2','N3 K2\nseed 1','N3 K2\nseed 2'])
    ax[0].set_ylabel('Cubic coefficient beta');ax[0].set_title('Fresh samples versus exact prediction')
    ax[1].plot(np.arange(1,25),exact['covariance']['full_real_eigenvalues'],'o',color='#176b87')
    ax[1].axhline(0,color='.5',lw=.8);ax[1].set_xlabel('Eigenvalue index');ax[1].set_ylabel('Real covariance eigenvalue')
    ax[1].set_title('Full N=2 field: rank 21 of 24')
    save(fig,'moments_and_covariance')
    fig,ax=plt.subplots(1,2,figsize=(10,3.7))
    sims=exact['similarity'];ax[0].bar(['Original','Similar matrices'],[s['white_real_third_norm2'] for s in sims],color=['#176b87','#b6463b'])
    ax[0].set_ylabel('Whitened real cubic tensor norm squared')
    ax[0].set_title('Identical holomorphic moments; different laws\nThree real probes, K=1')
    for i,(key,label) in enumerate([('archived_2_3','N2 K3'),('archived_3_2','N3 K2')]):
        cf=np.array(laws['laws'][key]); cf=cf[:,0]+1j*cf[:,1]
        if i==0:first=cf
        else:diff=abs(first-cf).reshape(5,16)
    ax[1].plot([.5,1,1.5,2,3],diff.mean(1),'o-',color='#176b87',label='Mean over directions')
    ax[1].plot([.5,1,1.5,2,3],diff.max(1),'s--',color='#b6463b',label='Maximum over directions')
    ax[1].set_xlabel('Fourier radius');ax[1].set_ylabel('Exact characteristic-function difference')
    ax[1].set_title('Archived projection, no sampling error');ax[1].legend(fontsize=8)
    save(fig,'representation_and_laws')
    fig,ax=plt.subplots(1,2,figsize=(10,3.9))
    for pair,color in [([2,3],'#176b87'),([1,8],'#b6463b')]:
        means=[];errors=[]
        for d in [1,2,3]:
            vals=np.array([r['test_logloss'] for r in learning if r['channels']==pair and r['degree']==d])
            means.append(vals.mean());errors.append(vals.std(ddof=1)/2)
        ax[0].errorbar([1,2,3],means,yerr=errors,fmt='o-',label=f'K={pair[0]} versus {pair[1]}',color=color)
    ax[0].axhline(np.log(2),color='.4',ls='--',label='Constant prediction')
    ax[0].set_xticks([1,2,3]);ax[0].set_xlabel('Polynomial degree');ax[0].set_ylabel('Held-out log loss')
    ax[0].set_title('Generic features: no log-loss gain');ax[0].legend(fontsize=8)
    for i,pair in enumerate([[2,3],[1,8]]):
        rows=[r for r in reg if r['channels']==pair and r['estimator']=='fitted']
        vals=np.array([r['improvement'] for r in rows])
        ax[1].errorbar(i,vals.mean(),yerr=vals.std(ddof=1)/2,fmt='o',color='#176b87')
    pop=json.loads((args.followup/'exact_cubic_risk.json').read_text())['populations']
    ax[1].plot([0,1],[1-p['risk'] for p in pop],'_',ms=17,color='#b6463b',label='Exact population optimum')
    ax[1].axhline(0,color='.5',lw=.8);ax[1].set_xticks([0,1],['K2 vs K3','K1 vs K8'])
    ax[1].set_ylabel('Squared-error improvement over constant')
    ax[1].set_title('One symmetry-defined cubic feature');ax[1].legend(fontsize=8)
    save(fig,'learning_controls')


if __name__=='__main__':main()
