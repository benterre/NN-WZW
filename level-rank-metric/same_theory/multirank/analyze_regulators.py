"""Continuum error, logarithmic endpoint bounds and joint-limit figures."""
import argparse,json,pickle,sys
from pathlib import Path
from fractions import Fraction
from functools import lru_cache
import numpy as np
import mpmath as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from regulators import BASE,Law,PATTERNS,POSITIONS,probe_scale,bank
from controlled_path import LaplaceRadials
from physical import PhysicalModel
from direct_wzw_progress import progress_run


def log_endpoint_bound(recipes,name,law,alpha,m):
    """Positive omitted-UV error propagated without converting tiny tails to float."""
    squares0=[];squaresm=[]
    for z in POSITIONS:
        lp=LaplaceRadials(law,alpha,z)
        @lru_cache(None)
        def term(f):
            r,n,wave=f;nu=mp.mpf(n)-2*mp.mpf(alpha)*(r-1)
            tail=mp.exp((r-1)*mp.mpf(law.logL(alpha)))*mp.mpf(law.p0)**(2*alpha*(r-1))*mp.mpf(law.eps)**(-nu)*mp.gammainc(nu,mp.mpf(law.eps)*law.uv,mp.inf)
            val=mp.mpf(abs(lp.radial(*f)[0]));return val,tail
        for pat in PATTERNS:
            e0=mp.mpf(0);em=mp.mpf(0)
            for (j,fs),(re,im) in recipes[name][pat].items():
                error=mp.mpf(0);product=mp.mpf(1)
                for f in fs:
                    v,b=term(f);error=error*(v+b)+product*b;product*=v
                coef=abs(mp.mpc(mp.mpf(re.numerator)/re.denominator,mp.mpf(im.numerator)/im.denominator))*abs(probe_scale(pat,z[:len(pat)]))
                if j==0:e0+=coef*error
                else:em+=coef*error/mp.mpf(m)**j
            squares0.append(e0**2);squaresm.append(em**2)
    def logged(s):return str(mp.log10(mp.sqrt(mp.fsum(s)/104))) if any(s) else None
    return {'log10_RMS_UV_bound_Gaussian':logged(squares0),'log10_RMS_UV_bound_width':logged(squaresm)}


def exponent(recipes,name,alpha,h):
    def b(r,n):
        if r==1:return Fraction(0)
        nu=n-2*alpha*(r-1)
        return 2*max(alpha,-h*alpha)*(r-1)+max(nu,-h*nu,Fraction(0))
    return max(sum((b(r,n) for r,n,w in fs),Fraction(0))/j for pat in PATTERNS for j,fs in recipes[name][pat] if j)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);a=ap.parse_args();inp=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    result={'continuum':[],'exact_exponent_endpoints':[],'bound_scope':'UV truncation only. Positive logarithmic bounds avoid binary64 underflow; independent high-precision checks control observed numerical discrepancies, not a universal interval enclosure.'}
    with (BASE/'results/exact_readout/radial_recipes.pkl').open('rb') as f:recipes=pickle.load(f)
    mp.mp.dps=45;ts=[.05/4**i for i in range(8)]
    with progress_run('WZW physical continuum error','Separate cutoff and width errors, retaining nonzero UV-tail bounds') as run:
        result['connected']=run.wait_connected(10)
        with run.task('Continuum and endpoint cells',total=4*len(ts),unit='cells') as task:
            for name in ['A','B']:
                ref=PhysicalModel.load(BASE.parent/'results/probes_main',name).evaluate();truth=(ref[:52]+1j*ref[52:]).reshape(13,4)
                for path in ['I','II']:
                    h=1 if path=='I' else 2
                    for alpha in [Fraction(-1,5),Fraction(6,5)]:result['exact_exponent_endpoints'].append({'model':name,'path':path,'alpha':str(alpha),'gamma':str(exponent(recipes,name,alpha,h))})
                    for t in ts:
                        law=Law(t**h,t**(-2 if path=='I' else -3),t);m=int(np.ceil(t**-6.25));c,b=bank(recipes,name,law,.18,POSITIONS)
                        cutoff=c[...,0]-truth;width=c[...,1:]@(float(m)**-np.arange(1,4))
                        row={'model':name,'path':path,'t':t,'width_analytic_only':m,'alpha':.18,'cutoff_RMS':float(np.linalg.norm(cutoff)/np.sqrt(104)),
                          'width_RMS':float(np.linalg.norm(width)/np.sqrt(104)),'total_continuum_RMS':float(np.linalg.norm(cutoff+width)/np.sqrt(104)),
                          'cutoff_worst_component':float(abs(cutoff).max()),'r_min':float(min(abs(z[i]-z[j]) for z in POSITIONS for i in range(4) for j in range(i))),
                          'epsilon_pUV':law.eps*law.uv,**log_endpoint_bound(recipes,name,law,.18,m)}
                        result['continuum'].append(row);task.advance()
    result['flush']=run.flush_ok
    summary=json.loads((inp/'results.json').read_text(encoding='utf-8'));arr=np.load(inp/'summary_arrays.npz')
    fig,ax=plt.subplots(1,2,figsize=(10.8,4.0))
    colors={'A':'#17689b','B':'#c85b30'}
    for name in ['A','B']:
        for path,ls in [('I','-'),('II','--')]:
            rr=[r for r in result['continuum'] if (r['model'],r['path'])==(name,path)]
            ax[0].loglog([r['t'] for r in rr],[r['cutoff_RMS'] for r in rr],ls,marker='o',color=colors[name],label=f'{name}, path {path}')
        leading=arr[name+'_leading'];alpha=arr['alpha']
        for i in range(3):ax[1].plot(alpha,leading[i]/leading[i].min(),label=f'{name}, t={ts[i]:g}',ls='-' if name=='A' else '--')
    ax[0].set_xlabel('Regulator parameter t');ax[0].set_ylabel('Gaussian target vs common continuum RMS');ax[0].legend(fontsize=8);ax[0].grid(alpha=.2)
    ax[1].set_xlabel('Spectral exponent alpha');ax[1].set_ylabel('Leading width-bias norm / cell minimum');ax[1].set_yscale('log');ax[1].set_ylim(.9,1e4);ax[1].legend(fontsize=7);ax[1].grid(alpha=.2)
    fig.suptitle('Cutoff control and shifting spectral optima (original fixed metric)');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/('regulator_limits.'+ext),dpi=180)
    plt.close(fig)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result['continuum'][-2:],indent=2))


if __name__=='__main__':main()
