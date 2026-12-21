"""Independent direct-complex determinant and D3-release consistency checks."""
import json,numpy as np
from pure_radial_probe import ROOT,FockPairing

def run():
    data=np.load(ROOT/'completion_ladder/PURE_GRADE4_POLYNOMIALS.npz');checks=[]
    for side in ['su2_3','su3_2']:
        cap=np.load(ROOT.parent/'audit'/f'{side}_grade4_physical_capability.npz');sectors=json.loads(str(cap['sectors_json']))
        for kind in ['ket','bra']:
            vectors=[]
            for ci in range(2):
                shape=cap[f'c{ci}_n0_{kind}'].shape[1];seed=720010+ci if kind=='ket' else 720020+ci
                pol=np.random.default_rng(seed).normal(size=shape)
                for n in range(5):
                    v=cap[f'c{ci}_n{n}_{kind}']@pol;vectors.append(v/np.linalg.norm(v))
            vectors=np.stack(vectors,axis=1);assert abs(vectors.T@vectors-np.eye(10)).max()<1e-10
            pair=FockPairing(sectors,vectors,5)
            for trial in range(2):
                rng=np.random.default_rng(720990+trial);gamma=np.zeros((5,5),complex)
                for i,j in data['variables']:gamma[i,j]=rng.normal()+1j*rng.normal()
                values=np.array([gamma[i,j] for i,j in data['variables']]);G=pair.basis_gram(gamma,True);q=[]
                for ci in range(2):
                    for n in range(5):
                        key=f'{side}_{kind}_c{ci}_n{n}'
                        q.append(np.sum(data[key+'_coefficients']*np.prod(values[None,:]**data[key+'_exponents'],axis=1)))
                scale=max(1.,float(abs(G).max()));error=float(abs(np.array(q)-np.diag(G)).max()/scale)
                off=float(abs(G-np.diag(np.diag(G))).max()/scale);assert max(error,off)<1e-10
                checks.append(dict(side=side,kind=kind,trial=trial,relative_complex_determinant_error=error,same_grade_other_channel_relative=off))
    mean=np.load(ROOT/'mean_frozen/PURE_ENSEMBLE_DESIGNS.npz');ladder=np.load(ROOT/'completion_ladder/RESPONSES.npz');consistency=[]
    for direction in ['A_to_B','B_to_A']:
        for role in ['source','target']:
            indices=[int(np.where(mean['x']==x)[0][0]) for x in ladder['x']]
            error=float(abs(mean[direction+'_'+role+'_design'][indices]-ladder[f'{direction}_{role}_D3_eps0.02_L524288']).max())
            assert error<1e-11;consistency.append(dict(direction=direction,role=role,primary_D3_vs_independent_W5_embedding_max_error=error))
    report=dict(status='PASS direct complex D4 pure polynomial and primary D3 consistency',checks=checks,consistency=consistency)
    (ROOT/'completion_ladder/VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':run()
