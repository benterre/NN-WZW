"""Trusted preparation only; freezes one small exploratory physical pilot."""
from polarized_fock_probe import *
import hashlib

def digest(p):return __import__('hashlib').sha256(Path(p).read_bytes()).hexdigest()

def main():
    D=2;states,sectors,W,mm,m=energy_states(D);pattern=CP.FockPattern(m,mm,D,charge=2,states=states);q=torch.eye(m,dtype=torch.float64)
    paths=[]
    for name in ['su2_3','su3_2']:
        r=ReducedTask(name,8 if name=='su2_3' else 6,6,depth=D);ref=CP.Reference(W,r.task.alg.n)
        syms=CP.compressed_symbols(ref,q,r.task.gmats,[-p for p in range(1,D+1)]);operators={key:pattern.batch_values(a) for key,a in syms.items()}
        arrays={'depth':D,'width':W,'sectors_json':json.dumps(sectors),'labels_json':json.dumps([x[0] for x in r.task.channels])}
        for ci,(label,_) in enumerate(r.task.channels):
            prim=CP.primary_states(pattern,q,ref,r.task.primary_pairs[label]);G0=torch.stack(prim)@torch.stack(prim).T;target=r.blocks[label].module.gram(0);sc=np.sqrt(target[0,0]/float(G0[0,0]));prim=[v*sc for v in prim];cache={}
            arrays[f'c{ci}_alpha']=float(r.task.alphas[label]);arrays[f'c{ci}_phi']=r.task.phi[label].numpy()
            for n in range(D+1):
                S=CP.module_states(pattern,operators,r.blocks[label].module.basis[n],prim,cache).numpy();L=r.lifts[label][n];Gplus=L@L.T
                arrays[f'c{ci}_n{n}_ket']=S.T@Gplus@r.c[label][n];arrays[f'c{ci}_n{n}_bra']=S.T@Gplus@r.d[label][n]
        for tag,x in [('train',np.array([.1,.25,.4])),('eval',np.linspace(.105,.395,30))]:
            arrays[tag+'_x']=x;cert=r.certified_curves(x,220);arrays[tag+'_y']=np.stack([cert[l] for l,_ in r.task.channels]).real
        path=ROOT/(name+'_physical_capability.npz');np.savez(path,**arrays);paths.append(path)
    protocol={'scope':'exploratory source-to-target physical mode-compression pilot; frozen before learned target scores; previous baseline/reference information known',
              'created_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
              'reference':'complete charge+2 energy-window Fock, width3, grade2; already physical Riesz states; no compressed-current reconstruction',
              'family':'flavour-preserving radial hole/particle maps U_h=v_h tensor I6 and U_p=v_p tensor I6; each v normalized in R3;12 retained quasi modes',
              'source':'SU2_3 both channels, physical block observations at x=.1,.25,.4',
              'target':'SU3_2 both channels; unseen x=.105..395 at30gridpoints',
              'training_seeds':[0,1,2],'steps':64,'learning_rate':.05,'selection':'source training loss only; no target reads',
              'baselines':['Hardy','three fixed random radial maps seeds80100..80102','source-trained shared parent radial compression','target-trained same family, same source-node pattern, explicitly target-labelled comparator'],
              'limitations':'fixed physical low-grade window, new shorter domain; no universal theorem, no runtime advantage, no independently preregistered significance',
              'hashes':{str(p.name):digest(p) for p in paths+[ROOT/'radial_worker.py',ROOT/'polarized_fock_probe.py']}}
    path=ROOT/'RADIAL_PILOT_PROTOCOL.json'
    if path.exists():raise RuntimeError('refuse overwrite frozen pilot')
    path.write_text(json.dumps(protocol,indent=2)+'\n');print(json.dumps(protocol,indent=2))

if __name__=='__main__':main()
