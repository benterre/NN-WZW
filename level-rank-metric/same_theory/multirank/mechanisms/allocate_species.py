"""Constrained two-species spectral/width design using literal pool polynomials.

Interpolation proposes settings; final values and untouched validation use direct
finite-annulus integrals. No global optimization certificate is claimed.
"""
import argparse,hashlib,json,pickle,sys,time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import differential_evolution,minimize,minimize_scalar
from scipy.special import jv
from run_mechanisms import BASE,HERE,Law,Engine,PATTERNS,POSITIONS,probe_scale,progress_run
from run_maps import FRESH


class CachedEngine(Engine):
    def __init__(self,law,alphas,positions,order,basis):
        super().__init__(law,alphas,positions,order);self.basis=basis;self.order=order
    def radial(self,r,power,wave):
        key=(r,power,wave)
        if key not in self.radials:
            z=sum(s*x for s,x in zip(wave,self.positions));bkey=(self.order,tuple(self.positions),power,wave)
            if bkey not in self.basis:self.basis[bkey]=jv(power,2*self.p*abs(z))*np.exp(-1j*power*np.angle(z))
            if z==0 and power>0:value=np.zeros(len(self.alphas),complex)
            else:
                weights=np.exp((r-1)*self.logL[:,None]-2*(r-1)*self.alphas[:,None]*self.logs)*self.w*self.p**power
                value=weights@self.basis[bkey]
            self.radials[key]=value
        return self.radials[key]


class Bank:
    def __init__(self,expressions,law,positions,alphas,run,basis=None):
        self.law=law;self.positions=positions;self.basis={} if basis is None else basis
        self.pools=sorted(set(pool for pat in PATTERNS for ps in expressions[pat] for pool in ps))
        ids={p:i+1 for i,p in enumerate(self.pools)};self.scalar=np.array([False]+[p[0][0]=='s' for p in self.pools])
        self.term_ids=[];self.coeffs=[];self.rows=[]
        for row,pat in enumerate(PATTERNS):
            for pools,c in expressions[pat].items():
                self.term_ids.append([ids[p] for p in pools]);self.coeffs.append(c);self.rows.append(row)
        length=max(map(len,self.term_ids));self.term_ids=np.array([r+[0]*(length-len(r)) for r in self.term_ids]);self.coeffs=np.asarray(self.coeffs);self.rows=np.asarray(self.rows)
        self.scales=np.array([[probe_scale(pat,z[:len(pat)]) for pat in PATTERNS] for z in positions]);self.tables=[];self.splines=[]
        with run.task('Species polynomial integration',total=len(positions),unit='positions') as task:
            for z in positions:
                table=self.integrate(alphas,z);self.tables.append(table)
                self.splines.append(CubicSpline(alphas,table,axis=0));task.advance()
    def integrate(self,alphas,z,order=28):
        e=CachedEngine(self.law,alphas,z,order,self.basis);rows=[np.pad(np.ones((len(alphas),1)),((0,0),(0,4)))]
        for pool in self.pools:
            poly=e.moment(pool);rows.append(np.pad(poly,((0,0),(0,5-poly.shape[1]))))
        return np.stack(rows,axis=1)
    def evaluate(self,a_s,a_g,m_s,m_g,direct=False,order=28):
        residual=[]
        for ix,z in enumerate(self.positions):
            both=self.integrate([a_s,a_g],z,order) if direct else self.splines[ix]([a_s,a_g])
            poly=np.where(self.scalar[:,None],both[0],both[1]);widths=np.where(self.scalar,m_s,m_g).astype(float)
            values=np.sum(poly*widths[:,None]**(-np.arange(5)),axis=1)
            products=np.prod(values[self.term_ids],axis=1);limits=np.prod(poly[:,0][self.term_ids],axis=1)
            row=np.zeros(len(PATTERNS),complex);np.add.at(row,self.rows,self.coeffs*(products-limits))
            residual.extend(row*self.scales[ix])
        return np.array(residual)


def error(x):return float(np.sqrt(np.sum(abs(x)**2)/104))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    with (BASE/'results/maps_v1/expressions.pkl').open('rb') as f:expressions=pickle.load(f)
    protocol={'law':Law().__dict__,'alpha_bounds':[-.5,1.3],'scalar_fraction_bounds':[.05,.95],'budgets':{'A':512,'B':5120},'scalar_pools':{'A':1,'B':5},'ghost_pools':{'A':1,'B':15},'metric':'sum of52 squared complex physical residual magnitudes/104, same fixed13 patterns and4 positions','selection':'Discovery positions only. Differential evolution on directly integrated polynomial splines, followed by constrained direct optimization and integer widths. No global certificate.','validation':'Four FRESH positions, fixed original13 patterns, revealed after selection file hash.','seed':20260922083,'smoke':args.smoke}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8');result={};arrays={};all_selected={}
    alpha=np.linspace(-.5,1.3,41 if args.smoke else 181)
    with progress_run('WZW species and width allocation','Constrained scalar/ghost design; frozen discovery metric and untouched positions',close_timeout=10) as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        for name in ['A','B']:
            start=time.process_time();budget=protocol['budgets'][name];ns=protocol['scalar_pools'][name];ng=protocol['ghost_pools'][name]
            bank=Bank(expressions[name],Law(),POSITIONS,alpha,run)
            def unpack(x):return (x[0],x[1],budget*x[2]/ns,budget*(1-x[2])/ng)
            def objective(x,direct=False):return error(bank.evaluate(*unpack(x),direct=direct))**2
            with run.task('Constrained numerical optimization',total=2,unit='phases') as task:
                opt=differential_evolution(objective,[(-.5,1.3),(-.5,1.3),(.05,.95)],rng=np.random.default_rng(protocol['seed']),popsize=8,maxiter=25 if args.smoke else 60,tol=1e-8,polish=True,workers=1)
                proposal=opt.x;proposal_value=np.sqrt(opt.fun);direct_value=np.sqrt(objective(proposal,True))
                refined=minimize(lambda x:objective(x,True),proposal,method='SLSQP',bounds=[(-.5,1.3),(-.5,1.3),(.05,.95)],options={'ftol':1e-12,'maxiter':8 if args.smoke else 30,'eps':2e-5})
                x=refined.x;as_,ag,ms,mg=unpack(x);neighbors=[]
                for ims in range(max(1,int(ms)-2),int(ms)+4):
                    img=int((budget-ns*ims)//ng)
                    if img<1:continue
                    delta=bank.evaluate(as_,ag,ims,img,direct=True)
                    neighbors.append(dict(scalar_width=ims,ghost_width=img,features=ns*ims+ng*img,error=error(delta)))
                chosen=min(neighbors,key=lambda r:r['error']);selected=dict(alpha_scalar=float(as_),alpha_ghost=float(ag),**chosen)
                common_width=budget/(ns+ng)
                common=minimize_scalar(lambda a:error(bank.evaluate(a,a,common_width,common_width))**2,bounds=(-.5,1.3),method='bounded',options={'xatol':1e-10})
                common_a=float(common.x);common= dict(alpha_scalar=common_a,alpha_ghost=common_a,scalar_width=int(common_width),ghost_width=int(common_width),features=budget,error=error(bank.evaluate(common_a,common_a,common_width,common_width,True)))
                zero=dict(alpha_scalar=0.,alpha_ghost=0.,scalar_width=int(common_width),ghost_width=int(common_width),features=budget,error=error(bank.evaluate(0.,0.,common_width,common_width,True)))
                rows={label:bank.evaluate(r['alpha_scalar'],r['alpha_ghost'],r['scalar_width'],r['ghost_width'],True) for label,r in [('selected',selected),('common',common),('zero',zero)]}
                high=bank.evaluate(as_,ag,chosen['scalar_width'],chosen['ghost_width'],True,36)
                result[name]=dict(budget=budget,selected=selected,common_equal_width=common,zero_equal_width=zero,continuous_proposal=proposal.tolist(),proposal_rms=float(proposal_value),direct_proposal_rms=float(direct_value),direct_refinement_success=bool(refined.success),direct_refinement_message=str(refined.message),continuous_final=x.tolist(),integer_neighbors=neighbors,order28_vs36_residual_max_error=float(np.max(abs(rows['selected']-high))),selection_cpu_seconds=time.process_time()-start)
                for label,values in rows.items():arrays[name+'_'+label+'_discovery']=values
                all_selected[name]={'selected':selected,'common':common,'zero':zero};task.advance(2)
            np.savez_compressed(out/'arrays.npz',**arrays)
        # Selection is immutable before inspecting held-out values.
        frozen=json.dumps(all_selected,indent=2)+'\n';(out/'frozen_selection.json').write_text(frozen,encoding='utf-8');result['frozen_selection_sha256']=hashlib.sha256(frozen.encode()).hexdigest()
        for name in ['A','B']:
            bank=Bank(expressions[name],Law(),FRESH,[-.5,1.3],run)
            for label,r in all_selected[name].items():
                delta=bank.evaluate(r['alpha_scalar'],r['alpha_ghost'],r['scalar_width'],r['ghost_width'],True)
                arrays[name+'_'+label+'_fresh']=delta
                result[name].setdefault('fresh',{})[label]={'rms':error(delta),'worst_complex_component':float(np.max(abs(delta)))}
                shaped=delta.reshape(4,13);groups={'JJ':slice(0,5),'JJJ':slice(5,7),'JJJJ':slice(7,10),'TT':slice(10,11),'TJ':slice(11,12),'TJJ':slice(12,13)}
                result[name]['fresh'][label]['sector_rms']={g:float(np.sqrt(np.mean(abs(shaped[:,ix])**2)/2)) for g,ix in groups.items()}
        np.savez_compressed(out/'arrays.npz',**arrays)
    result['relay_flush_ok']=run.flush_ok
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({'output':str(out),'relay_connected':result['relay_connected'],'relay_flush_ok':run.flush_ok}))


if __name__=='__main__':main()
