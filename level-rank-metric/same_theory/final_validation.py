"""New OPE configurations, current/stress Ward residuals, and fine-cutoff cost."""
from pathlib import Path
import argparse,copy,hashlib,json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from direct_wzw_progress import progress_run
from physical import PhysicalModel,probe_scale
from build_probes import PATTERNS

NEW=[(1.67+.22j,.83-.19j,.77-.21j,-.04+.02j),
     (1.33-.14j,.79+.24j,.36+.08j,-.11-.05j),
     (1.51+.13j,1.02-.16j,.25-.13j,.19-.12j),
     (1.28-.27j,.68+.18j,.21+.04j,-.08+.07j)]

def vector(model,positions,eta=None,epsilon=0):
    values=np.asarray([model.correlator(p,z[:len(p)],eta,epsilon)*probe_scale(p,z) for p in PATTERNS for z in positions])
    return np.r_[values.real,values.imag]

def ward(model,epsilon,delta):
    z=[.7+.1j+delta,.7+.1j,.12-.03j,-.11+.02j]
    corr=lambda p,zz:model.correlator(p,zz,epsilon=epsilon)
    actual3=corr((0,1,2),z[:3]);pred3=1j*corr((2,2),z[1:3])/(z[0]-z[1])-1j*corr((1,1),z[1:3])/(z[0]-z[2])
    actual4=corr((0,0,2,2),z)
    pred4=1.5*corr((2,2),z[2:])/(z[0]-z[1])**2-1j*corr((0,1,2),z[1:])/(z[0]-z[2])-1j*corr((0,1,2),[z[1],z[3],z[2]])/(z[0]-z[3])
    actualt=corr(('T',0,0),z[:3]);c2=corr((0,0),z[1:3]);step=1e-6
    def dz(which):
        pts=z[1:3].copy();pts[which]+=step;xp=corr((0,0),pts);pts[which]-=2*step;xm=corr((0,0),pts)
        pts=z[1:3].copy();pts[which]+=1j*step;yp=corr((0,0),pts);pts[which]-=2j*step;ym=corr((0,0),pts)
        return ((xp-xm)-1j*(yp-ym))/(4*step)
    predt=c2/(z[0]-z[1])**2+c2/(z[0]-z[2])**2+dz(0)/(z[0]-z[1])+dz(1)/(z[0]-z[2])
    return {'three':float(abs(actual3-pred3)/max(abs(pred3),1e-10)),
            'four':float(abs(actual4-pred4)/max(abs(pred4),1e-10)),
            'TJJ':float(abs(actualt-predt)/max(abs(predt),1e-10))}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=False);root=Path(__file__).resolve().parent/'results'
    protocol={'new_positions':[[[z.real,z.imag] for z in row] for row in NEW],'method':'bounded_quadratic','information':'original discovery only','epsilons':[.002,.0005],
              'steps':160,'relative_error_tolerances':[.01,.02,.05],
              'ward_epsilons':[0.,.01,.002,.0005],'OPE_separations':[.1,.04,.02],
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'no_fit_on_new_probes':True}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');models={n:PhysicalModel.load(root/'probes_main',n) for n in ['A','B']};target=vector(models['A'],NEW);scale=float(np.linalg.norm(target)/np.sqrt(len(target)));result={'target_rms':scale,'runs':[],'ward':[]};arrays={'target':target}
    cost=json.loads((root/'final_comparison/summary.json').read_text())['cost'];fits=json.loads((root/'fine_calibration/results.json').read_text())['runs']
    with progress_run('Same theory: final physics validation','CPU untouched configurations and spectator Ward checks after cutoff refinement') as run:
        result['relay_connected']=run.wait_connected(timeout=10)
        with run.task('Finer-cutoff fresh physical predictions',total=16,unit='fits') as task:
            for row in fits:
                if row['information']!='discovery':continue
                name=row['model'];value=vector(models[name],NEW,row['final_eta'],row['epsilon']);error=np.linalg.norm(value-target)/np.sqrt(len(target));c=cost[name]
                total=c['current_construction_seconds']+c['denominator_and_coset_seconds']+c['diagram_compilation_seconds']+c['initialization_grid_seconds']['mean']+row['seconds']+1000*c['forward_seconds']['mean']
                result['runs'].append({'model':name,'epsilon':row['epsilon'],'seed':row['seed'],'physical_error':float(error),'relative_error':float(error/scale),'training_seconds':row['seconds'],'scenario_total_seconds':total})
                arrays[f"{name}_{row['epsilon']}_{row['seed']}"]=value;task.advance()
        with run.task('Spectator current and stress Ward identities',total=24,unit='configurations') as task:
            for name,model in models.items():
                for epsilon in protocol['ward_epsilons']:
                    for delta in protocol['OPE_separations']:
                        result['ward'].append({'model':name,'epsilon':epsilon,'separation':delta,**ward(model,epsilon,delta)});task.advance()
        result['frontier']=[]
        for tolerance in protocol['relative_error_tolerances']:
            for name in ['A','B']:
                eligible=[]
                for eps in protocol['epsilons']:
                    group=[r for r in result['runs'] if r['model']==name and r['epsilon']==eps]
                    if max(r['relative_error'] for r in group)<=tolerance:eligible.append({'epsilon':eps,'mean_seconds':float(np.mean([r['scenario_total_seconds'] for r in group])),'max_relative_error':max(r['relative_error'] for r in group)})
                result['frontier'].append({'model':name,'tolerance':tolerance,'best':min(eligible,key=lambda x:x['mean_seconds']) if eligible else None})
    result['relay_flush_ok']=run.flush_ok;np.savez_compressed(out/'arrays.npz',**arrays);(out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['frontier'],indent=2))

if __name__=='__main__':main()
