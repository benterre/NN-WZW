"""Two-resolution Richardson estimator of the actual free-field correlators.

This is a signed combination of expectations, not a new positive current law.
It uses no target values and adds no fitted readout. Independent noisy estimates
would have variance 4 V(epsilon/2)+V(epsilon), plus any chosen covariance term.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from physical import PhysicalModel
from final_validation import ward,vector,NEW

class Extrapolated:
    def __init__(self,base):self.base=base
    def __getattr__(self,name):return getattr(self.base,name)
    def evaluate(self,eta=None,epsilon=0.,jacobian=False):
        if not epsilon:return self.base.evaluate(eta,epsilon,jacobian)
        a=self.base.evaluate(eta,epsilon/2,jacobian);b=self.base.evaluate(eta,epsilon,jacobian)
        if jacobian:return tuple(2*x-y for x,y in zip(a,b))
        return 2*a-b
    def correlator(self,pattern,positions,eta=None,epsilon=0.,jacobian=False):
        if not epsilon:return self.base.correlator(pattern,positions,eta,epsilon,jacobian)
        a=self.base.correlator(pattern,positions,eta,epsilon/2,jacobian);b=self.base.correlator(pattern,positions,eta,epsilon,jacobian)
        if jacobian:return tuple(2*x-y for x,y in zip(a,b))
        return 2*a-b

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False);root=Path(__file__).resolve().parent/'results'
    protocol={'epsilons':[.002,.0005,.000125],'formula':'2 m(epsilon/2) - m(epsilon)','coefficients_fixed_from_first-order_bias_cancellation':True,'Ward_separations':[.1,.04,.02],
              'positive_probability_claim':False,'no_target_fit':True,'trained_fit_input':'fine_calibration at epsilon=.0005, discovery only'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');models={n:PhysicalModel.load(root/'probes_main',n) for n in ['A','B']};target=vector(models['A'],NEW);result={'rows':[],'trained_rows':[]}
    with progress_run('Same theory: cutoff bias repair','CPU signed two-resolution estimator, kept distinct from a positive sampling law') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Bias cancellation and spectator stress checks',total=12,unit='cases') as task:
            for name,base in models.items():
                for epsilon in protocol['epsilons']:
                    for mode,model in [('raw',base),('extrapolated',Extrapolated(base))]:
                        value=vector(model,NEW,epsilon=epsilon);checks=[ward(model,epsilon,d) for d in protocol['Ward_separations']]
                        result['rows'].append({'model':name,'epsilon':epsilon,'mode':mode,'relative_fresh_error':float(np.linalg.norm(value-target)/np.linalg.norm(target)),**{kind+'_max_relative_residual':max(c[kind] for c in checks) for kind in ['three','four','TJJ']}});task.advance()
        fits=json.loads((root/'fine_calibration/results.json').read_text())['runs']
        # Parameter-trained predictions are checked separately. Extrapolating
        # an already calibrated finite-cutoff fit can undo its compensation.
        for row in fits:
            if row['information']!='discovery' or row['epsilon']!=.0005:continue
            name=row['model'];eta=row['final_eta']
            for mode,model in [('raw',models[name]),('extrapolated',Extrapolated(models[name]))]:
                value=vector(model,NEW,eta,.0005)
                result['trained_rows'].append({'model':name,'seed':row['seed'],'mode':mode,'relative_fresh_error':float(np.linalg.norm(value-target)/np.linalg.norm(target))})
    result['relay_flush_ok']=run.flush_ok;(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['rows'],indent=2))

if __name__=='__main__':main()
