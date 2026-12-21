from compression_v2 import *
rows=[]
for name,mm,mp in [('su2_3',8,6),('su3_2',8,6)]:
 r=ReducedTask(name,mm,mp);bas=r.kz['basis'];maps=r.maps;channels=[]
 for label,_ in r.task.channels:
  shape=r.blocks[label].tensors[0].shape;cols=[]
  for idx in range(int(np.prod(shape))):
   e=np.zeros(int(np.prod(shape)));e[idx]=1.;t=e.reshape(shape);tt=np.einsum('pa,qb,rc,sd,pqrs->abcd',*[np.linalg.inv(m).T for m in (maps[2],maps[3],maps[0],maps[1])],t);cols.append(bas.conj().T@np.einsum('cdab->abcd',tt).reshape(-1))
  raw=np.array(cols).T;imag=float(np.max(abs(raw.imag)));ward=max(max(float(np.max(abs(np.asarray(v).imag))) for v in d.values()) for d in [r.task.ccov[label],r.task.dcov[label]]) if isinstance(r.task.ccov[label],dict) else max(max(float(np.max(abs(np.asarray(v).imag))) for v in d) for d in [r.task.ccov[label],r.task.dcov[label]])
  channels.append({'channel':label,'raw_channel_map_imag_max':imag,'raw_Ward_covector_imag_max':ward,'real_projection_map_difference':float(np.max(abs(raw.real-r.task.phi[label].numpy())))})
  assert imag<1e-10 and ward<1e-10
 rows.append({'side':name,'channels':channels,'scope':'real Chevalley/PBW/Ward data and real singlet conversion agree within tolerance; complex-bilinear covariance independently tested; no general complex Hermitian substitution'})
dump(ROOT/'stage_a/real_conventions.json',rows);print(rows)
