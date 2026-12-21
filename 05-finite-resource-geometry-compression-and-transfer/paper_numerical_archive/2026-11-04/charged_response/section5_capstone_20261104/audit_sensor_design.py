"""Post-confirmation analytic audit; no new labels or training.
Public-operator greedy target sensing is a stronger acquisition comparator.
"""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'design_probe'))
from paired_covector import load_systems,source_design,target_design,posterior,predictive_risk
a,b,p=load_systems();f0=.5**.5;sigma=.05;out=[]
xs=np.repeat(np.linspace(.12,.88,33),2);readouts=np.tile(np.eye(2),(33,1))
testx=np.repeat(np.linspace(.11,.89,79),2);testw=np.tile(np.eye(2),(79,1))
for direction,s,t,pp in [('A_to_B',a,b,f0*p),('B_to_A',b,a,f0*p.T)]:
 hs=source_design(s,[.16,.28,.62,.78],np.tile([1.,0.],(4,1)))
 test=target_design(t,pp,testx,testw);candidate=target_design(t,pp,xs,readouts)
 covariance=np.eye(2);chosen=[];risks=[predictive_risk(test,covariance)]
 for n in range(12):
  prospective=[]
  for h in candidate:
   v=covariance@h
   updated=covariance-np.outer(v,v)/(sigma*sigma+h@v)
   prospective.append(predictive_risk(test,updated))
  j=int(np.argmin(prospective));h=candidate[j];v=covariance@h
  covariance-=np.outer(v,v)/(sigma*sigma+h@v)
  chosen.append(j);risks.append(predictive_risk(test,covariance))
 ht=target_design(t,pp,[.2],[[1.,0.]])
 out.append(dict(direction=direction,selected_candidate_indices=chosen,target_greedy_risk_by_observations=risks,
                 source4_target1_fixed_sensor_risk=predictive_risk(test,posterior(np.vstack([hs,ht]))),
                 equal_total5_optimized_target_risk=risks[5]))
(ROOT/'state_confirmation/SUPPLEMENTARY_SENSOR_AUDIT.json').write_text(json.dumps({
 'status':'post-confirmation analytic robustness audit; not an amended frozen primary gate',
 'interpretation':'All operators public; stronger target-only readout/location selection. Greedy is not claimed globally optimal. No universal equal-total-data advantage follows from the fixed-sensor result.',
 'rows':out},indent=2)+'\n')
print(json.dumps(out,indent=2))
