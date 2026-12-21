"""Separately frozen reverse-direction extension; forward frozen code unchanged."""
from pathlib import Path
import datetime,json,hashlib,sys
import numpy as np
import preparation_family as f
ROOT=Path(__file__).resolve().parent/'reverse';ROOT.mkdir(exist_ok=True)
def dependency_hashes():
 files=[Path(__file__),Path(f.__file__),Path(f.__file__).with_name('probe_kz_unknown_frame.py')]
 old=f.get_systems.__globals__['OLD'];files.extend([old/'nnwzw/blocks/kz.py',old/'nnwzw/blocks/transport.py'])
 return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def configure():
 a,b=f.get_systems();f.A=b;f.B=a;f.P=np.real_if_close(f.tr.solve_pairing(b,a)['P']).real;f.P0=float(f.tr.u1_factor(.5))*f.P
 f.UT=f.transports(b,f.XT);f.UV=f.transports(b,f.XV);f.UE=f.transports(b,f.XE)
 f.BT=f.transports(a,f.XT)@np.linalg.inv(f.P0);f.BV=f.transports(a,f.XV)@np.linalg.inv(f.P0);f.BE=f.transports(a,f.XE)@np.linalg.inv(f.P0)
 f.HS=f.UT.transpose(0,2,1);f.HSV=f.UV.transpose(0,2,1);f.HSE=f.UE.transpose(0,2,1);f.HT=f.BT;f.HTV=f.BV;f.HTE=f.BE;f.ROOT=ROOT

def main():
 mode=sys.argv[1]
 if mode=='freeze':
  assert not (ROOT/'FREEZE.json').exists()
  spec=dict(status='Separately frozen prospective reverse-direction extension; forward outcomes known; no reverse outcomes inspected',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),dependencies_sha256=dependency_hashes(),direction='SU(3)2 -> SU(2)3',families=[193101,193102,193103,193104,193105],noise_seeds=[82301,82302,82303,82304,82305],settings='Unchangedforwardconfiguration: publicKZ/P0/Fourierprior, unknown nonlinearpreparationell(s),2×tanh32,Adam.01,1200epochs,sourcevalidationevery25,64sourceobservationscharged,0target;equal-totalnative-targetcomparators',primary_rule='source neural duality target RRMS<.10 in allfive; no neural/exactGLS or equal-total superiority required/claimed')
  (ROOT/'FREEZE.json').write_text(json.dumps(spec,indent=2)+'\n');print('Reverse freeze',spec['dependencies_sha256'])
 elif mode=='confirmation':
  spec=json.loads((ROOT/'FREEZE.json').read_text());assert dependency_hashes()==spec['dependencies_sha256'];configure();rows=[]
  for fs,ns in zip(spec['families'],spec['noise_seeds']):
   row=f.run_family(fs,ns,'confirmation');rows.append(row);print(fs,row['RRMS'],flush=True)
  result=dict(protocol=spec,results=rows,means={k:float(np.mean([r['RRMS'][k] for r in rows])) for k in rows[0]['RRMS']},primary_finite_gate=all(r['RRMS']['source_neural_duality']<.10 for r in rows))
  (ROOT/'CONFIRMATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'means':result['means'],'primary_finite_gate':result['primary_finite_gate']},indent=2))
if __name__=='__main__':main()
