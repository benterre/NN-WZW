"""Frozen actual-radial pure-charged-probe designs for fresh learning tasks."""
from pathlib import Path
import sys,json,hashlib,datetime,time
import numpy as np
from scipy.integrate import solve_ivp
from pure_radial_probe import PureProbe,RadialBank,systems,ROOT

def full_transport(system,xs,x0=.2):
    out=np.empty((len(xs),2,2),complex);r0=system['residue_0'];r1=system['residue_1']
    for mask,end in [(xs<x0,float(xs.min())),(xs>=x0,float(xs.max()))]:
        if not np.any(mask):continue
        solution=solve_ivp(lambda x,y:((r0/x+r1/(x-1))@y.reshape(2,2)).ravel(),(x0,end),np.eye(2,dtype=complex).ravel(),method='DOP853',rtol=2e-12,atol=2e-14,dense_output=True)
        assert solution.success
        out[mask]=solution.sol(xs[mask]).T.reshape(-1,2,2)
    return out

def relative(a,b):return float(np.linalg.norm(a-b)/np.linalg.norm(b))

def run():
    dest=ROOT/'radial_frozen';dest.mkdir(exist_ok=True)
    if (dest/'PROTOCOL.json').exists():raise RuntimeError('Existing frozen physical responses must be preserved.')
    audit=ROOT.parent/'audit'
    dependencies=[Path(__file__),ROOT/'pure_radial_probe.py',audit/'su2_3_grade3_physical_capability.npz',audit/'su3_2_grade3_physical_capability.npz']
    spec=dict(status='FROZEN physical-response export before fresh radial banks and learning-family outcomes',
              utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),D=3,width=524288,seeds=[950441,950442,950443,950444],
              canonical_source_seed=950441,heldout_target_seeds=[950442,950443,950444],
              regulator=dict(epsilon=.02,lower=.001,upper=400.),outer_radius=1.,inner_radius='S(x)=x',
              xgrid=np.linspace(.1,.4,31).tolist(),basepoint=.2,
              geometry='One fixed coherent charge+2 sourceket; unknown2Dcoherentcharge-2bra. Onefixedtargetbra; incoming2Dchargedketpreparedbyreferencepairing.',
              primary_observable='7-globalrotation RaoBlackwell estimator ofpurechargedmatrixelement; rawconditionalmatrixelement also retained separately',
              rotation_note='Cyclicfrequency-angle symmetryaverage is unbiased fororiginalisotropicfrequencylaw; no samplewhitening orpositiveGram imposed',
              radial_note='Actual elementaryfields evaluated oninnercircleS=x withweight1/2Jacobian; onlyknownchannel spectator/external prefactor supplied. NativeGamma depends onx.',
              physics_accuracy='reportnativevsCAR-D3,vsfullKZ,rawvsrotationprojected; no allgradelocalpointclaim',
              source_hashes={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in dependencies})
    (dest/'PROTOCOL.json').write_text(json.dumps(spec,indent=2)+'\n')
    start=time.perf_counter();xs=np.array(spec['xgrid']);a,b,p=systems();x0=.2;P0=x0**(1/6)*(1-x0)**(1/3)*p
    probes={name:PureProbe(name) for name in ['su2_3','su3_2']}
    roles=[];ref={};meta=[]
    transports={'su2_3':full_transport(a,xs),'su3_2':full_transport(b,xs)}
    for direction,sname,tname,pair in [('A_to_B','su2_3','su3_2',P0),('B_to_A','su3_2','su2_3',P0.T)]:
        s,t=probes[sname],probes[tname]
        v,vs=s.public_sensor('source');w,ws=t.public_sensor('target',pair)
        roles.append((direction,s,t,v,w,pair));meta.append(dict(direction=direction,source_sensor=vs,target_sensor=ws,source_v=v.tolist(),target_w=w.tolist()))
        ref[direction+'_source_CAR_design']=np.stack([s.source(np.eye(4),x,v,True) for x in xs])[:,None,:]
        ref[direction+'_target_CAR_design']=np.stack([t.target(np.eye(4),x,w,pair,True) for x in xs])[:,None,:]
        ref[direction+'_source_KZ_design']=np.einsum('nij,j->ni',transports[sname],v)[:,None,:]
        ref[direction+'_target_KZ_design']=np.einsum('i,nij,jk->nk',w,transports[tname],np.linalg.inv(pair))[:,None,:]
        ref[direction+'_P0']=pair
    ref['x']=xs;np.savez(dest/'REFERENCE.npz',**ref)
    rows=[]
    for seed in spec['seeds']:
        bank=RadialBank(spec['width'],seed,R=1.,slope=1.)
        arrays={'x':xs};gamma=np.stack([bank.gamma(x) for x in xs]);arrays['Gamma']=gamma
        for direction,s,t,v,w,pair in roles:
            source=[];target=[];source_raw=[];target_raw=[]
            for x,g in zip(xs,gamma):
                source.append(s.source(g,x,v,True));target.append(t.target(g,x,w,pair,True))
                source_raw.append(s.source(g,x,v,False));target_raw.append(t.target(g,x,w,pair,False))
            arrays[direction+'_source_design']=np.stack(source)[:,None,:]
            arrays[direction+'_target_design']=np.stack(target)[:,None,:]
            arrays[direction+'_source_raw_design']=np.stack(source_raw)[:,None,:]
            arrays[direction+'_target_raw_design']=np.stack(target_raw)[:,None,:]
            for role in ['source','target']:
                native=arrays[direction+'_'+role+'_design'];raw=arrays[direction+'_'+role+'_raw_design'];car=ref[direction+'_'+role+'_CAR_design'];full=ref[direction+'_'+role+'_KZ_design']
                rows.append(dict(seed=seed,direction=direction,role=role,native_to_CAR_RRMS=relative(native,car),native_to_fullKZ_RRMS=relative(native,full),raw_conditional_to_projected_RRMS=relative(raw,native),maximum_node_relative_to_KZ=float(max(np.linalg.norm(v-w)/np.linalg.norm(w) for v,w in zip(native,full)))))
        path=dest/f'L{spec["width"]}_seed{seed}.npz';np.savez(path,**arrays)
    report=dict(status='COMPLETED_ALL_NEW_RADIAL_BANKS_RETAINED',protocol=spec,metadata=meta,rows=rows,
                interface='NPZ keys A_to_B_source_design,target_design and B_to_A_* each[x,1,2]; targetdesign ALREADYincludesP0^-1. No additionalpairingmultiplication.',
                scalar_multiplex='Use two distinct publicx geometries percontrol toobtain2complexmeasurements withonefixedket; source.1/.4publicobservability conditionabout5.9.',
                elapsed_seconds=time.perf_counter()-start)
    (dest/'RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':run()
