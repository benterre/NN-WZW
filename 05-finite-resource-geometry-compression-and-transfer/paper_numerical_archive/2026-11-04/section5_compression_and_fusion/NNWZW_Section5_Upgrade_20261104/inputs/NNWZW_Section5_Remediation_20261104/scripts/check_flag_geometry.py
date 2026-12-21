from common import *
import torch,importlib.util
spec=importlib.util.spec_from_file_location('p2f',ORIGINAL/'scripts/run_phase2f_charged_training.py');F=importlib.util.module_from_spec(spec);spec.loader.exec_module(F);F.N_REF=3
task,blk,_,_=F.build_task(F.side_data('su2_3'),8,6);F.calibrate_primaries(task,blk);task.freeze_quotient({l:blk[l].module for l,_ in task.channels},F.TAU)
q=task.ref.hardy_isometry(8,6);u=np.eye(14);t=.2;i=0;j=8;u[i,i]=u[j,j]=np.cos(t);u[i,j]=-np.sin(t);u[j,i]=np.sin(t);qr=q@u
c=task.coefficients(torch.tensor(q,dtype=F.CP.TORCH_DTYPE));cr=task.coefficients(torch.tensor(qr,dtype=F.CP.TORCH_DTYPE))
r={'configuration':'su2_3_m8+6','mixing_angle':t,'total_projector_max_change':float(np.max(abs(q@q.T-qr@qr.T))),'sea_projector_max_change':float(np.max(abs(q[:,:8]@q[:,:8].T-qr[:,:8]@qr[:,:8].T))),'coefficient_max_change':max(float(torch.max(abs(c[k]-cr[k]))) for k in c),'conclusion':'actual observable depends on polarized flag, not solely total retained projector; allowed gauge O(m_minus)xO(m_plus), not all O(m)'}
assert r['total_projector_max_change']<1e-12 and r['coefficient_max_change']>1e-8
write(BASE/'corrected/flag_geometry_check.json',r);print(json.dumps(r,indent=2))
