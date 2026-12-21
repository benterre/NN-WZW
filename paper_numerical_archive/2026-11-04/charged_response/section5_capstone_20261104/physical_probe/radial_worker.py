"""Learner: reads one physical-probe capability, no algebra/backend/evaluator."""
from pathlib import Path
import sys,json,itertools,time
import numpy as np
import torch
DT=torch.float64

def determinant(a):
    k=a.shape[-1]
    if k==0:return torch.ones(a.shape[:-2],dtype=DT)
    total=torch.zeros(a.shape[:-2],dtype=DT)
    for perm in itertools.permutations(range(k)):
        inversions=sum(perm[i]>perm[j] for i in range(k) for j in range(i+1,k))
        term=torch.ones(a.shape[:-2],dtype=DT)
        for i,j in enumerate(perm):term=term*a[...,i,j]
        total=total+((-1)**inversions)*term
    return total

class PhysicalRadial:
    def __init__(self,path):
        self.cap=np.load(path);self.D=int(self.cap['depth']);self.W=int(self.cap['width'])
        self.sectors=json.loads(str(self.cap['sectors_json']));self.m=self.W*6;self.blocks=[]
        for h in range(self.D+1):
            columns=[i for i,x in enumerate(self.sectors) if len(x[0])==h]
            H=sorted(set(tuple(self.sectors[i][0]) for i in columns));P=sorted(set(tuple(self.sectors[i][1]) for i in columns))
            hi={v:i for i,v in enumerate(H)};pi={v:i for i,v in enumerate(P)}
            oh=list(itertools.combinations(range(6),h));op=list(itertools.combinations(range(6),h+2))
            self.blocks.append((columns,H,P,oh,op,[hi[tuple(self.sectors[i][0])] for i in columns],[pi[tuple(self.sectors[i][1])] for i in columns],torch.tensor([self.sectors[i][2] for i in columns],dtype=DT)))
        self.data=[]
        for ci,label in enumerate(json.loads(str(self.cap['labels_json']))):
            entries=[]
            for n in range(self.D+1):
                entries.append((torch.tensor(self.cap[f'c{ci}_n{n}_ket'],dtype=DT),torch.tensor(self.cap[f'c{ci}_n{n}_bra'],dtype=DT)))
            self.data.append((label,float(self.cap[f'c{ci}_alpha']),torch.tensor(self.cap[f'c{ci}_phi'],dtype=DT),entries))
    def T(self,vh,vp):
        vh=vh/torch.linalg.vector_norm(vh);vp=vp/torch.linalg.vector_norm(vp)
        Uh=torch.kron(vh.reshape(-1,1),torch.eye(6,dtype=DT));Up=torch.kron(vp.reshape(-1,1),torch.eye(6,dtype=DT));blocks=[]
        for columns,H,P,oh,op,hi,pi,sign in self.blocks:
            if not H:continue
            h=len(H[0]);k=len(P[0])
            if h:
                ha=Uh[torch.tensor(H)[:,None,:,None],torch.tensor(oh)[None,:,None,:]]
                dh=determinant(ha)
            else:dh=torch.ones((len(H),1),dtype=DT)
            pa=Up[torch.tensor(P)[:,None,:,None],torch.tensor(op)[None,:,None,:]];dp=determinant(pa)
            small=torch.einsum('ia,ib,i->abi',dh[hi],dp[pi],sign).reshape(len(oh)*len(op),len(columns))
            full=torch.zeros((len(oh)*len(op),len(self.sectors)),dtype=DT)
            full[:,columns]=small;blocks.append(full)
        return torch.cat(blocks,dim=0)
    def predict(self,vh,vp,x):
        T=self.T(vh,vp);pred=[]
        for label,alpha,phi,entries in self.data:
            co=[]
            for ket,bra in entries:co.append(phi@((T@bra).T@(T@ket)).reshape(-1))
            coeff=torch.stack(co)
            powers=torch.tensor([[float(z)**(alpha+n) for n in range(self.D+1)] for z in x],dtype=DT)
            pred.append(powers@coeff)
        return torch.stack(pred)

def run(cap,out,seed,steps):
    t0=time.perf_counter();model=PhysicalRadial(cap);x=model.cap['train_x'];truth=torch.tensor(model.cap['train_y'],dtype=DT)
    rng=np.random.default_rng(90100+seed);h=np.zeros(model.W);h[-1]=1.;p=np.zeros(model.W);p[0]=1.
    if seed:h=h+.2*rng.normal(size=model.W);p=p+.2*rng.normal(size=model.W)
    vh=torch.nn.Parameter(torch.tensor(h,dtype=DT));vp=torch.nn.Parameter(torch.tensor(p,dtype=DT));opt=torch.optim.Adam([vh,vp],lr=.05)
    history=[];best=float('inf');state=None
    for step in range(steps+1):
        opt.zero_grad();pred=model.predict(vh,vp,x);loss=((pred-truth)**2).sum()/(truth**2).sum()
        history.append({'step':step,'training_RRMS':float(torch.sqrt(loss).detach())})
        if float(loss.detach())<best:best=float(loss.detach());state=(vh.detach().numpy().copy(),vp.detach().numpy().copy())
        if step<steps:loss.backward();opt.step()
    out=Path(out);out.mkdir(parents=True,exist_ok=True);np.savez(out/'selected_radial.npz',vh=state[0],vp=state[1])
    (out/'run.json').write_text(json.dumps({'seed':seed,'steps':steps,'lr':.05,'selection':'minimum source training loss; no target/validation/test data','source_capability':str(cap),'history':history,'wall_seconds':time.perf_counter()-t0},indent=2)+'\n')

if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
