"""Correct diagnostics by deterministic replay without modifying frozen fits."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from finite_fields import Law,models_with_stress,generate,forward
from run_learning import TRAIN,TEACHER,matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from direct_wzw_progress import progress_run


def kernel_drift(J,J0):
    a=J.T@J;b=J0.T@J0;c=J.T@J0
    return float(np.sqrt(max(0.,np.linalg.norm(a)**2+np.linalg.norm(b)**2-2*np.linalg.norm(c)**2))/np.linalg.norm(b))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    inp=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=False);data=json.loads((inp/'results.json').read_text(encoding='utf-8'))
    if data.get('diagnostic_schema'):raise ValueError('This replay is for historical production_v2 only; new runs already have corrected diagnostics')
    protocol=json.loads((inp/'protocol.json').read_text(encoding='utf-8'));models=models_with_stress();rows=[];last=None
    with progress_run('WZW independent response diagnostics','Correct gradient units and calculate the output response kernel without a dense matrix') as run:
        connected=run.wait_connected(10)
        with run.task('Replayed fitted networks',total=len(data['runs']),unit='fits') as task:
            for r in data['runs']:
                key=(r['model'],r['arm'],r['repetition'])
                if key!=last:
                    seed=protocol['seed']+r['repetition']*100+10000*(r['model']=='B')
                    jets=generate(models[r['model']],Law(),(r['alpha_scalar'],r['alpha_ghost']),protocol['width_per_pool'],protocol['training_networks'],TRAIN,np.random.default_rng(seed))
                    initial,j0=forward(models[r['model']],jets,np.zeros(4));teacher,_=forward(models[r['model']],jets,TEACHER);J0=matrix(j0)
                    per=np.real(np.einsum('szoa,szo->sa',np.conj(j0),initial-teacher))/(2*initial.shape[1]*initial.shape[2])
                    rv=np.r_[(initial-teacher).real.ravel(),(initial-teacher).imag.ravel()];grad=J0.T@rv/len(rv)
                    assert np.allclose(per.mean(axis=0),grad,rtol=1e-11,atol=1e-10)
                    last=key
                pred,j=forward(models[r['model']],jets,r['parameters']);J=matrix(j)
                cov=np.cov(per,rowvar=False);assert np.allclose(cov,np.asarray(r['initial_gradient_covariance'])/4,rtol=2e-10,atol=1e-8)
                rows.append({'model':r['model'],'arm':r['arm'],'repetition':r['repetition'],'algorithm':r['algorithm'],
                   'parameter_Gram_relative_drift':r['response_kernel_relative_drift'],'response_kernel_relative_drift':kernel_drift(J,J0),
                   'optimizer_gradient_covariance':cov.tolist(),'gradient_mean_identity_max_error':float(np.max(abs(per.mean(axis=0)-grad)))})
                task.advance()
    result={'source_sha256':hashlib.sha256((inp/'results.json').read_bytes()).hexdigest(),'rows':rows,
      'correction':'Original named kernel drift was parameter-Gram drift; original per-example gradient covariance used twice the optimizer gradient and is divided by four. Training parameters/losses are unchanged.',
      'relay_connected':connected,'relay_flush_ok':run.flush_ok}
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps({'replayed':len(rows),'flush':run.flush_ok}))


if __name__=='__main__':main()
