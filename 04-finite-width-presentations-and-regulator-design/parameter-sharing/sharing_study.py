"""Focused Appendix B sharing study; CPU, fixed readouts, retained exact moments.

The old circuit, Gaussian elimination, pair partitions, radial quadrature and
arithmetic evaluator are reused. This module adds labelled frequency/phase
pools and a common-scalar-amplitude elimination group. No affine benchmark
enters the forward compiler. One Rich session is owned by main().
"""
from __future__ import annotations
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import gzip
import hashlib
import inspect
from importlib.metadata import version
import json
import math
from pathlib import Path
import pickle
import sys
import time
from datetime import datetime,timezone
import numpy as np
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.special import jv, logsumexp
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stress"))
import reproduce_finite_width_figures as old
from circuit_moments import MomentReducer
from full_rank_bank import operator
from pair_block_graph import PairGraphBuilder, counts_key
from dag_engine import ArithmeticGraph, _prune, evaluate_dag
from shared_coefficients import ONE, ZERO, _group_fourier, _add_term, multiply_coefficient
from radial_cache import CachedRadialEvaluator
from wzw_progress import progress_run
from gaussian_paths import GaussianReadoutEvaluator
from spectral import SpectralLaw

ROOT = Path(__file__).resolve().parent
SECTION = ROOT.parent
OUT = SECTION.parent / "tmp/parameter-sharing"
CORE = old.CORE
REGULATORS = {"R1":"exponential", "R2":"smooth-ir", "R3":"symmetric"}
WIDTHS = {"R1":(256,4096), "R2":(256,4096), "R3":(64,256,1024,4096)}
PATTERNS = {"TT":("T","T"), **{f"J{i}J{j}":(f"J{i}",f"J{j}") for i in range(1,4) for j in range(i,4)},
            **{f"TJ{i}":("T",f"J{i}") for i in range(1,4)},
            "TTT":("T","T","T"), "J1J2J3":("J1","J2","J3")}

def jwrite(path, value):
    def default(v):
        if isinstance(v, np.ndarray): return v.tolist()
        if isinstance(v, complex): return [float(v.real),float(v.imag)]
        if isinstance(v, np.generic): return v.item()
        if isinstance(v, Path): return str(v)
        raise TypeError(type(v).__name__)
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,default=default,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temp.replace(path)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@dataclass(frozen=True)
class Law:
    frequencies: str
    phases: str
    amplitudes: str
    @property
    def id(self): return "".join("S" if x=="shared" else "I" for x in (self.frequencies,self.phases,self.amplitudes))
    @property
    def category(self):
        return "C" if self.id=="SSS" else ("B" if self.id=="ISS" else "A")
    def counts(self,s,g):
        nf=1 if self.frequencies=="shared" else s+g
        nd=1 if self.phases=="shared" else s
        na=1 if self.amplitudes=="shared" else s
        return dict(radii=nf,angles=nf,phases=nd,scalar_amplitudes=na,
                    ghost_amplitudes=2*g,total=2*nf+nd+na+2*g)

LAWS = tuple(Law(*flags) for flags in product(("shared","independent"),repeat=3))
BYID = {law.id:law for law in LAWS}
def laws(side,valid=True):
    result=LAWS if side=="C" else (BYID["SSI"],BYID["III"])
    return tuple(v for v in result if not valid or side=="W" or v.category!="C")

class SharingReducer(MomentReducer):
    """Integrate common scalar Gaussians jointly, preserving original labels."""
    def __init__(self,*args,common_amplitudes=False,**kwargs):
        super().__init__(*args,mode="shared",**kwargs)
        self.common_amplitudes=common_amplitudes

    @lru_cache(maxsize=None)
    def positioned(self,node,slot):
        item=self.source.nodes[node]
        if item[0]=="constant": return self.engine.linear(((1,item[1]),))
        if item[0]=="field":
            kind,sid,d=item[1]
            amplitude="b0" if kind=="s" and self.common_amplitudes else sid
            atom=kind,amplitude,d,slot,sid
            return self.engine.intern(("field",atom),(atom,))
        if item[0]=="linear": return self.engine.linear((self.positioned(c,slot),w) for c,w in item[1])
        return self.engine.mul(self.positioned(item[1],slot),self.positioned(item[2],slot))

    def covariance(self,first,second):
        k,amplitude,d,slot,sid=first
        q,other,e,point,tid=second
        if amplitude!=other: return 0
        if (k=="s") != (q=="s"): return 0
        coefficient=F(1); radicand=F(1)
        if k=="s":
            if sid==tid: coefficient=self.source.lambdas[sid]
            else: radicand=self.source.lambdas[sid]*self.source.lambdas[tid]
        elif not _group_fourier(tuple(sorted(((k,d,slot),(q,e,point)))),len(self.positions),"draft","shared"):
            return 0
        label=(tuple(sorted(((k,sid,d,slot),(q,tid,e,point)))),radicand)
        if label not in self.kernels:
            node=self.engine.intern(("kernel",self.kernel_serial),())
            self.kernel_serial+=1; self.kernels[label]=node
            self.kernel_patterns[node]=(label,F(1))
        return self.engine.linear(((self.kernels[label],coefficient),))

def compile_conditional(side,pattern,common_amplitudes,progress=None):
    engine,model=old.construct_models("23")[side]
    roots,scales=zip(*(operator(engine,model,x) for x in pattern))
    reducer=SharingReducer(engine,tuple(range(len(pattern))),common_amplitudes=common_amplitudes,
        max_nodes=2500000, max_local_terms=200000, elimination_order="minimum-overlap")
    # MomentReducer's loop accepts the package Reporter interface.
    root=reducer.reduce(roots,reporter=progress)
    expression=defaultdict(F)
    for monomial,coefficient in reducer.expand_kernels(root,max_terms=2000000).items():
        labels=tuple(sorted(reducer.kernel_patterns[n][0] for n in monomial))
        expression[labels]+=coefficient
    return {k:(F(v),F(0)) for k,v in expression.items() if v}, math.prod(scales),reducer.diagnostics

def phase_pool(law,sid): return "scalar" if law.phases=="shared" else sid
def frequency_pool(law,sid): return "frequency" if law.frequencies=="shared" else sid

@lru_cache(maxsize=50000)
def pair_fourier(label,insertions,law):
    atoms,radicand=label
    first,second=atoms
    rows={}
    if first[0]=="s":
        for signs in product((-1,1),repeat=2):
            phases=defaultdict(int); waves=defaultdict(lambda:[0]*insertions)
            coefficient=1+0j
            for (kind,sid,d,slot),sign in zip(atoms,signs):
                phases[phase_pool(law,sid)]+=sign
                waves[frequency_pool(law,sid)][slot]+=sign
                coefficient*=sign*(1j*sign)**d
            key=(tuple(sorted(phases.items())),tuple(sorted((p,tuple(w)) for p,w in waves.items())))
            _add_term(rows,key,(F(coefficient.real),F(coefficient.imag)))
    else:
        pattern=tuple((k,d,i) for k,_,d,i in atoms)
        for (_,wave),coefficient in _group_fourier(pattern,insertions,"draft","shared").items():
            key=((),((frequency_pool(law,first[1]),wave),))
            _add_term(rows,key,coefficient)
    return {k:v for k,v in rows.items() if v!=ZERO}

class SharingGraphBuilder(PairGraphBuilder):
    def __init__(self,insertions,law):
        super().__init__(insertions); self.law=law

    def pair_moment(self,counts):
        # Full-ensemble elementary normal ordering, not conditional ordering.
        # Only ISS has nonzero regulated coincident holomorphic scalar pairs.
        centered=[];ordinary=[]
        for label,n in counts:
            atoms,_=label
            if self.law.id=="ISS" and atoms[0][0]==atoms[1][0]=="s" and atoms[0][3]==atoms[1][3] and atoms[0][1]!=atoms[1][1]:
                centered.append((label,n))
            else: ordinary.append((label,n))
        if not centered: return super().pair_moment(counts)
        rows=[[] for _ in range(max(1,sum(n for _,n in counts)))]
        for removed in product(*(range(n+1) for _,n in centered)):
            remaining=ordinary+[(label,n-m) for (label,n),m in zip(centered,removed) if n>m]
            coefficient=F((-1)**sum(removed)*math.prod(math.comb(n,m) for (_,n),m in zip(centered,removed)))
            node=1
            for (label,_),m in zip(centered,removed):
                for _ in range(m):node=self.multiply(node,self.block_pairs(((label,1),)))
            for i,child in enumerate(super().pair_moment(tuple(sorted(remaining)))):
                rows[i].append((self.multiply(node,child),(coefficient,F(0))))
        return tuple(self.linear(row) for row in rows)

    @lru_cache(maxsize=150000)
    def block_pairs(self,counts):
        # A block is one repeated neuron. Gaussian Wick pairing happened before
        # this step: no extra (2m-1)!! is inserted for its scalar factors.
        degree=defaultdict(lambda:[0,0]); normalizer=F(1)
        combined={((),()):ONE}
        for label,multiplicity in counts:
            atoms,radicand=label
            normalizer*=radicand**multiplicity
            for kind,sid,d,slot in atoms:
                p=frequency_pool(self.law,sid)
                degree[p][0]+=multiplicity
                degree[p][1]+=multiplicity*(d+int(kind=="s")+(F(1,2) if kind!="s" else 0))
            local=pair_fourier(label,self.observable.insertions,self.law)
            for _ in range(multiplicity):
                updated={}
                for (phases,waves),coefficient in combined.items():
                    for (ph2,wv2),c2 in local.items():
                        ph=defaultdict(int,phases);wv={p:list(w) for p,w in waves}
                        for p,c in ph2: ph[p]+=c
                        for p,w in wv2:
                            if p not in wv: wv[p]=[0]*self.observable.insertions
                            wv[p]=[a+b for a,b in zip(wv[p],w)]
                        key=(tuple(sorted((p,c) for p,c in ph.items() if c)),tuple(sorted((p,tuple(w)) for p,w in wv.items())))
                        _add_term(updated,key,multiply_coefficient(coefficient,c2))
                combined={k:v for k,v in updated.items() if v!=ZERO}
        rows=[]
        for (phases,waves),coefficient in combined.items():
            if phases: continue
            node=1
            for p,wave in waves:
                n,harmonic=degree[p];harmonic=int(harmonic)
                if not any(wave) and harmonic: node=0; break
                c=(F(1),F(0))
                if next((v for v in wave if v),1)<0:
                    wave=tuple(-v for v in wave);c=(F((-1)**harmonic),F(0))
                coefficient=multiply_coefficient(coefficient,multiply_coefficient(c,(F((1j**harmonic).real),F((1j**harmonic).imag))))
                node=self.multiply(node,self.intern(("radial",(F(n,2),harmonic,wave))))
            if node:
                if normalizer!=1:
                    rn,rd=math.isqrt(normalizer.numerator),math.isqrt(normalizer.denominator)
                    if rn*rn==normalizer.numerator and rd*rd==normalizer.denominator:
                        coefficient=multiply_coefficient(coefficient,(F(rn,rd),F(0)))
                    else: node=self.multiply(node,self.intern(("radial",("sqrt",normalizer.numerator,normalizer.denominator))))
                rows.append((node,coefficient))
        return self.linear(rows)

def compile_graph(expression,insertions,law):
    builder=SharingGraphBuilder(insertions,law)
    degree=max((len(groups) for groups in expression),default=1)
    rows=[[] for _ in range(max(1,degree))]
    for groups,coefficient in expression.items():
        for i,child in enumerate(builder.pair_moment(counts_key(groups))):
            if child: rows[i].append((child,coefficient))
    nodes,outputs,refs=_prune(builder.nodes,tuple(builder.linear(r) for r in rows))
    return ArithmeticGraph(nodes,outputs,refs,dict(law=law.id,algorithm="labelled-pool-conditional-pair-partitions",insertions=insertions,
        exact_zero_degrees=[i for i,r in enumerate(outputs) if nodes[r][0]=="zero"]))

class SharingRadial(CachedRadialEvaluator):
    def radial(self,symbol):
        if symbol[0]=="sqrt":
            if symbol not in self.radials:
                self.radials[symbol]=np.full(len(self.alphas),math.sqrt(symbol[1]/symbol[2]),dtype=np.clongdouble)
                self.radial_absolute[symbol]=abs(self.radials[symbol])
            return self.radials[symbol]
        return super().radial((float(symbol[0]),symbol[1],symbol[2]))

@lru_cache(maxsize=1)
def compiler_digest():
    text="\n".join(inspect.getsource(x) for x in (SharingReducer,SharingGraphBuilder,pair_fourier,phase_pool,frequency_pool,compile_conditional,compile_graph))
    text+="".join(sha(CORE/f) for f in ("readout_circuit.py","circuit_moments.py","pair_block_graph.py","shared_coefficients.py"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]
def path_for(side,name,amplitudes): return OUT/"conditional"/compiler_digest()/f"{side}_{name}_{amplitudes}.pkl.gz"
def graph_path(side,name,law):
    suffix=('_factorized_v2' if law.frequencies=='independent' else '_canonical_v1') if name=='TTT' else ''
    if name=='TTT':suffix+='_'+sha(ROOT/'sharing_label_reduction.py')[:12]
    return OUT/"graphs"/compiler_digest()/f"{side}_{name}_{law.id}{suffix}.pkl.gz"
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,"wb",compresslevel=5) as f: pickle.dump(value,f,protocol=5)
def load(path):
    with gzip.open(path,"rb") as f: return pickle.load(f)


@lru_cache(maxsize=None)
def independent_readout(side, observable, directory):
    from higher_correlators import compile_one
    return compile_one(("23", side, PATTERNS[observable], directory))

def freeze():
    OUT.mkdir(exist_ok=True)
    design = old.configuration()[1]
    primary = design["disk_primary"]
    validation = design["disk_validation"]
    assert primary.shape==(64,2) and validation.shape==(16,2)
    hashes=json.loads((SECTION/"methods/inputs/position-hashes.json").read_text())
    for key,value in (("disk_primary",primary),("disk_validation",validation)):
        assert hashlib.sha256(np.asarray(value, dtype="<c16").tobytes()).hexdigest()==hashes[key],key
    triples=np.array([[.4+.2j,-.1+.3j,.21-.43j],[-.61+.04j,.17-.33j,.34+.19j],[.72-.11j,-.23-.31j,.08+.65j]])
    position_file=OUT/"positions.npz"
    if position_file.exists():
        with np.load(position_file) as previous:
            assert np.array_equal(previous['primary'],primary) and np.array_equal(previous['validation'],validation)
            assert np.array_equal(previous['three'],triples)
    else:np.savez_compressed(position_file,primary=primary,validation=validation,three=triples,
        primary_ids=np.arange(64),validation_ids=np.arange(64,80))
    eps=json.loads((SECTION/"methods/current/protocol.json").read_text())["epsilons"]
    protocol=dict(version=1,device="CPU",alpha_domain=[-1.5,1.5],epsilon_domain=[1e-4,.2],
        epsilon_boundary=0,matched_alpha=[0,.5,1],matched_epsilon={r:eps[v] for r,v in REGULATORS.items()},
        widths=WIDTHS,annulus=[.01,1000],position_hashes=hashes,
        readout="Unchanged direct SU(2)_3; same-parent SU(6)_1 minus affine SU(3)_2 stress; elementary normal order",
        objective="sqrt(mean(abs((10/9)*(z-w)**4*TT-1)**2)) on original 64 pairs",
        initial_alpha=np.linspace(-1.5,1.5,13),initial_epsilon=np.geomspace(1e-4,.2,13),
        refinement="three pooled local 5-by-5 grid refinements; competitive coarse-basin coverage audited from pooled evaluations; higher-order selected checks; no global optimum claim",
        laws=[dict(id=l.id,**l.__dict__,category_C=l.category,counts_W=l.counts(1,1),counts_C=l.counts(5,15)) for l in LAWS],
        sources={p.relative_to(SECTION).as_posix():sha(p) for p in [Path(__file__),ROOT/'sharing_label_reduction.py',ROOT/'sharing_checks.py',ROOT/'sharing_report.py',ROOT/'test_sharing_study.py',SECTION/'stress/reproduce_finite_width_figures.py',CORE/'build_rank_circuits.py',CORE/'full_rank_bank.py',CORE/"readout_circuit.py",CORE/"circuit_moments.py",CORE/"pair_block_graph.py",CORE/"radial_cache.py",CORE/"shared_coefficients.py",CORE/'gaussian_paths.py',CORE/'native_graph.py',CORE.parent/'spectral.py']})
    existing_protocol=OUT/'protocol.json'
    if existing_protocol.exists():
        previous=json.loads(existing_protocol.read_text())
        protected=('stress/reproduce_finite_width_figures.py','methods/engine/readout_circuit.py',
            'methods/engine/build_rank_circuits.py','methods/engine/full_rank_bank.py')
        old_hashes={k.replace('\\','/'):v for k,v in previous.get('sources',{}).items()}
        for key in protected:
            if key in old_hashes and old_hashes[key]!=sha(SECTION/key):
                raise ValueError('Frozen physical readout source changed; restore it or use a new --output directory: '+key)
    jwrite(OUT/"environment.json",dict(python=sys.version,executable=sys.executable,numpy=version('numpy'),scipy=version('scipy'),
        tqdm=version('tqdm'),rich=version('rich'),device='CPU',
        accumulation_dtype=np.dtype(np.longdouble).name))
    jwrite(OUT/"protocol.json",protocol)
    (OUT/"protocol.sha256").write_text(sha(OUT/"protocol.json")+"\n")
    jwrite(OUT/"protocol_versions"/(sha(OUT/"protocol.json")+".json"),protocol)
    return protocol

def build(names,progress):
    old.select("gmpy2")
    jobs=[(side,name,a) for side in ("W","C") for name in names for a in (("independent",) if side=="W" else ("independent","shared"))]
    with progress.task("Compile labelled Gaussian readouts",total=len(jobs),unit="readouts") as task:
        for side,name,a in jobs:
            path=path_for(side,name,a)
            if not path.exists():
                started=time.perf_counter()
                expression,factor,diagnostics=compile_conditional(side,PATTERNS[name],a=="shared")
                dump(path,dict(expression=expression,factor=factor,diagnostics=diagnostics,seconds=time.perf_counter()-started))
            task.advance()
    jobs=[(side,name,law) for side in ("W","C") for name in names for law in laws(side)]
    with progress.task("Compile exact sharing frequency/phase partitions",total=len(jobs),unit="graphs") as task:
        for side,name,law in jobs:
            path=graph_path(side,name,law)
            if not path.exists():
                record=load(path_for(side,name,law.amplitudes if side=="C" else "independent"))
                expression=record["expression"]
                if name=="TTT":
                    from sharing_label_reduction import normalize_expression
                    expression=normalize_expression(expression,law)
                if name=='TTT' and law.frequencies=='independent':
                    from sharing_label_reduction import compile_factorized
                    graph=compile_factorized(expression,len(PATTERNS[name]),law)
                else:graph=compile_graph(expression,len(PATTERNS[name]),law)
                dump(path,dict(graph=graph,factor=record["factor"],conditional_terms=len(expression),
                    original_conditional_terms=len(record["expression"])))
            task.advance()

def evaluate(side,name,law,positions,alphas,epsilon,regulator,order=24,ir=.01,uv=1000):
    record=load(graph_path(side,name,law))
    record["graph"].metadata.setdefault("exact_zero_degrees",[i for i,r in enumerate(record["graph"].outputs) if record["graph"].nodes[r][0]=="zero"])
    answer=[];arithmetic=[]
    for point in positions:
        radial=SharingRadial(alphas,point,ir=ir,uv=uv,epsilon=epsilon,regulator=REGULATORS.get(regulator,regulator),order=order,max_cache_bytes=64*1024**2)
        values,metadata=evaluate_dag(record["graph"],radial)
        answer.append(values*record["factor"])
        arithmetic.append(metadata)
    return np.stack(answer,axis=-1),arithmetic

class BatchRadial(SharingRadial):
    """Same quadrature with a vector of (alpha,epsilon) settings; shared Bessels."""
    def __init__(self,configs,positions,regulator,order=20):
        configs=np.asarray(configs,float)
        super().__init__(configs[:,0],positions,epsilon=0,regulator=REGULATORS[regulator],order=order,
                         ir=.01,uv=1000,max_cache_bytes=64*1024**2)
        self.epsilons=configs[:,1].astype(np.longdouble)
        p,w=self.quadrature(0.)
        self.log_L=logsumexp(np.log(w)[None,:]+self.batch_R(p)+(2*self.alphas[:,None]-1)*np.log(p)[None,:],axis=1)
        self.bessels={}

    def batch_R(self,p):
        eps=self.epsilons[:,None];r=-eps*p[None,:]
        if self.regulator=="symmetric":r-=eps/p[None,:]
        elif self.regulator=="smooth-ir":
            positive=self.epsilons>0
            r[positive]+=np.log(-np.expm1(-p[None,:]/eps[positive]))
        return r

    def _weights(self,half_degree,power,radius):
        panels=max(1,int(np.ceil((self.uv-self.ir)*radius/np.pi)))
        key=half_degree,power,panels
        p,w=self.quadrature(radius)
        if key in self.weight_matrices:
            values=self.weight_matrices.pop(key);self.weight_matrices[key]=values
            return p,values
        logw=(np.log(w)[None,:]+self.batch_R(p)+(power-1)*np.log(p)[None,:]
              +(half_degree-1)*self.log_L[:,None]-2*(half_degree-1)*self.alphas[:,None]*np.log(p)[None,:])
        values=np.exp(logw)
        if values.nbytes<=self.max_cache_bytes:
            while self.weight_matrices and self.weight_bytes+values.nbytes>self.max_cache_bytes:
                _,oldw=self.weight_matrices.popitem(last=False);self.weight_bytes-=oldw.nbytes
            self.weight_matrices[key]=values;self.weight_bytes+=values.nbytes
        return p,values

    def radial(self,symbol):
        if symbol[0]=="sqrt":return super().radial(symbol)
        symbol=float(symbol[0]),symbol[1],symbol[2]
        if symbol not in self.radials:
            degree,h,wave=symbol;z=sum(c*v for c,v in zip(wave,self.positions));r=abs(z)
            if r==0 and h:
                value=np.zeros(len(self.alphas),complex);absolute=np.zeros(len(self.alphas))
            else:
                p,weights=self._weights(degree,h,r)
                key=h,wave
                if key not in self.bessels:self.bessels[key]=jv(h,np.asarray(2*r*p,float)).astype(np.longdouble)
                integrand=weights*self.bessels[key][None,:]
                value=np.sum(integrand,axis=1)*np.exp(-1j*h*np.angle(z))
                absolute=np.sum(abs(integrand),axis=1)
            self.radials[symbol]=value;self.radial_absolute[symbol]=absolute
        return self.radials[symbol]

@lru_cache(maxsize=40)
def graph_record(side,name,lawid):
    record=load(graph_path(side,name,BYID[lawid]));graph=record["graph"]
    graph.metadata.setdefault("exact_zero_degrees",[i for i,r in enumerate(graph.outputs) if graph.nodes[r][0]=="zero"])
    return record

@lru_cache(maxsize=12)
def native_plan(side,name,lawid):
    from native_graph import prepare_graph
    return prepare_graph(graph_record(side,name,lawid)["graph"])

def batch_position(job):
    output,regulator,configs,point,names,order=job
    global OUT;OUT=Path(output)
    answer={};diagnostics={};started=time.perf_counter()
    # Bounded chunks avoid settings x quadrature-node memory spikes.
    for offset in range(0,len(configs),32):
        radial=BatchRadial(configs[offset:offset+32],point,regulator,order)
        for side in ("W","C"):
            for name in names:
                for law in laws(side):
                    record=graph_record(side,name,law.id)
                    if name=='TTT':
                        from native_graph import evaluate_dag_native
                        values,meta=evaluate_dag_native(record["graph"],radial,prepared=native_plan(side,name,law.id))
                    else:values,meta=evaluate_dag(record["graph"],radial)
                    key=side+"_"+name+"_"+law.id
                    answer.setdefault(key,[]).append(values*record["factor"])
                    diagnostics[key]=dict(nodes=meta["graph_nodes"],radials=meta["radial_integrals"],
                        max_roundoff=float(np.max(meta["roundoff_indicator"])))
    return {k:np.concatenate(v,axis=1) for k,v in answer.items()},dict(seconds=time.perf_counter()-started,graphs=diagnostics)

@lru_cache(maxsize=1)
def execution_digest():
    definitions='\n'.join(inspect.getsource(v) for v in (SharingRadial,BatchRadial,batch_position))
    definitions+=''.join(sha(CORE/v) for v in ('radial_cache.py','shared_coefficients.py','dag_engine.py','native_graph.py','native_graph.c'))
    definitions+=str((version('numpy'),version('scipy'),np.dtype(np.longdouble).name))
    return hashlib.sha256(definitions.encode()).hexdigest()

def batch_run(configs,regulator,positions,names,tag,progress,workers=4,order=20):
    configs=np.unique(np.asarray(configs,float),axis=0)
    digest=hashlib.sha256(configs.tobytes()+np.asarray(positions).tobytes()+str((regulator,names,order,compiler_digest())).encode()).hexdigest()[:20]
    if 'TTT' in names:digest=hashlib.sha256((digest+'existing-native-TTT-v1').encode()).hexdigest()[:20]
    digest=hashlib.sha256((digest+execution_digest()+(sha(ROOT/'sharing_label_reduction.py') if 'TTT' in names else '')).encode()).hexdigest()[:20]
    folder=OUT/"batches"/(tag+"_"+digest);folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"design.npz",configs=configs,positions=positions)
    missing=[i for i in range(len(positions)) if not (folder/f"position_{i:03d}.npz").exists()]
    if missing:
        with progress.task(tag,total=len(missing),unit="positions") as task:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures={pool.submit(batch_position,(str(OUT),regulator,configs,positions[i],names,order)):i for i in missing}
                for future in as_completed(futures):
                    i=futures[future];values,meta=future.result()
                    np.savez_compressed(folder/f"position_{i:03d}.npz",**values)
                    jwrite(folder/f"position_{i:03d}.json",meta);task.advance()
    bank={}
    for i in range(len(positions)):
        with np.load(folder/f"position_{i:03d}.npz") as data:
            for k in data.files:bank.setdefault(k,[]).append(data[k])
    bank={k:np.stack(v,axis=-1) for k,v in bank.items()}
    jwrite(folder/"metadata.json",dict(regulator=regulator,order=order,compiler_digest=compiler_digest(),
        execution_digest=execution_digest(),sharing_reduction_sha256=sha(ROOT/'sharing_label_reduction.py') if 'TTT' in names else None,
        protocol_sha256=sha(OUT/"protocol.json"),tag=tag,settings=len(configs),positions=len(positions),names=names))
    return configs,bank,folder

def scores(coefficient,width,positions):
    prediction=np.polynomial.polynomial.polyval(1/width,coefficient)
    return np.sqrt(np.mean(abs(prediction*(positions[:,0]-positions[:,1])**4/.9-1)**2,axis=-1))

def search(progress,workers=4,regulators=("R3",)):
    protocol=freeze();build(["TT"],progress)
    positions=np.load(OUT/"positions.npz")["primary"]
    for regulator in regulators:
        epsilon=np.unique(np.r_[np.geomspace(1e-4,.2,13),protocol["matched_epsilon"][regulator],0.])
        configs,bank,_=batch_run(list(product(np.linspace(-1.5,1.5,13),epsilon)),regulator,positions,["TT"],
            regulator+"_coarse",progress,workers)
        histories=[]
        da=.25;de=np.log(.2/1e-4)/12
        for iteration in range(3):
            candidates=[]
            for key,coefficient in bank.items():
                for width in WIDTHS[regulator]:
                    error=scores(coefficient,width,positions)
                    positive=np.where(configs[:,1]>0)[0]
                    best=positive[np.argmin(error[positive])]
                    a,e=configs[best]
                    for aa,ee in product(a+np.linspace(-da/2,da/2,5),np.log(e)+np.linspace(-de/2,de/2,5)):
                        candidates.append((np.clip(aa,-1.5,1.5),np.clip(np.exp(ee),1e-4,.2)))
                    histories.append(dict(iteration=iteration,key=key,L=width,alpha=a,epsilon=e,error=float(error[best])))
            existing={tuple(x) for x in configs}
            candidates=[v for v in sorted(set(candidates)) if tuple(v) not in existing]
            if candidates:
                new,newbank,_=batch_run(candidates,regulator,positions,["TT"],regulator+f"_refine_{iteration}",progress,workers)
                configs=np.r_[configs,new]
                bank={k:np.concatenate((v,newbank[k]),axis=1) for k,v in bank.items()}
            da/=4;de/=4
        selections=[]
        for key,coefficient in bank.items():
            side,_,lawid=key.split("_")
            for width in WIDTHS[regulator]:
                error=scores(coefficient,width,positions);positive=np.where(configs[:,1]>0)[0]
                best=positive[np.argmin(error[positive])];a,e=configs[best]
                zero=np.where(configs[:,1]==0)[0];ib=zero[np.argmin(error[zero])]
                selections.append(dict(side=side,law=lawid,L=width,alpha=float(a),epsilon_B=float(e),
                    selection_error=float(error[best]),best_zero_boundary_error=float(error[ib]),
                    zero_boundary_alpha=float(configs[ib,0]),category="A" if side=="W" else BYID[lawid].category,
                    search_resolution_alpha=da,search_resolution_log_epsilon=de,
                    alpha_boundary=bool(abs(a)==1.5),epsilon_boundary=bool(e<=1e-4 or e>=.2)))
        # Freeze selection before any reserved evaluation.
        jwrite(OUT/(regulator+"_selected.json"),dict(records=selections,history=histories,protocol_sha256=sha(OUT/"protocol.json")))
        np.savez_compressed(OUT/(regulator+"_selection_bank.npz"),configs=configs,positions=positions,**bank)

class GaussianRadial(SharingRadial):
    """Existing endpoint-preserving spectral integration in the Gaussian path."""
    def radial(self,symbol):
        if symbol[0]=="sqrt":return super().radial(symbol)
        if symbol not in self.radials:
            degree,h,wave=symbol;z=sum(c*v for c,v in zip(wave,self.positions));r=abs(z)
            values=[]
            for a in self.alphas:
                law=SpectralLaw(float(a),self.epsilon,self.ir,self.uv,self.regulator,self.order)
                if r==0 and h:value=0j
                else:value=(law.L**(float(degree)-1)*law.radial_integral(h-1-2*(float(degree)-1)*float(a),h,r)*np.exp(-1j*h*np.angle(z)))
                values.append(value)
            self.radials[symbol]=np.asarray(values,complex);self.radial_absolute[symbol]=abs(self.radials[symbol])
        return self.radials[symbol]

class LabelledGaussian(GaussianReadoutEvaluator):
    """Same Gaussian product evaluator, with labelled mixed pair kernels."""
    def __init__(self,positions,law,alpha=0,**kwargs):
        super().__init__(positions,**kwargs)
        self.sharing_law=law
        self.radial=GaussianRadial([alpha],positions,**kwargs,max_cache_bytes=64*1024**2)
        self.builder=SharingGraphBuilder(len(positions),law)
        self.label_cache={}

    def labelled_pair(self,label,subtract=True):
        atoms,_=label
        if subtract and self.sharing_law.id=="ISS" and atoms[0][0]==atoms[1][0]=="s" and atoms[0][3]==atoms[1][3]:return 0j
        if label not in self.label_cache:
            root=self.builder.block_pairs(((label,1),))
            nodes,outputs,refs=_prune(self.builder.nodes,(root,))
            graph=ArithmeticGraph(nodes,outputs,refs,dict(exact_zero_degrees=[],insertions=len(self.positions)))
            v,_=evaluate_dag(graph,self.radial);self.label_cache[label]=complex(v[0,0])
        return self.label_cache[label]

    def evaluate_labelled(self,record):
        terms=[complex(float(c[0]),float(c[1]))*math.prod(self.labelled_pair(label) for label in labels)
               for labels,c in record["expression"].items()]
        return complex(math.fsum(t.real for t in terms),math.fsum(t.imag for t in terms))*record["factor"]

def reference(name,positions):
    from higher_correlators import reference as actual_reference
    return actual_reference("23",PATTERNS[name],positions)

def scale(name,positions):
    from higher_correlators import scale as actual_scale
    return actual_scale(PATTERNS[name],np.asarray(positions))

@lru_cache(maxsize=80)
def normalized_record(side,name,amplitudes,lawid):
    from sharing_label_reduction import normalize_expression
    record=load(path_for(side,name,amplitudes))
    return dict(expression=normalize_expression(record["expression"],BYID[lawid]),factor=record["factor"])

def continuum_checks(progress):
    freeze();names=["TT","J1J1","J2J2","J3J3","TJ3","J1J2","J1J2J3","TTT"]
    # Only conditional polynomials are required; no finite graph is substituted.
    old.select("gmpy2")
    for side,name,a in product(("W","C"),names,("independent","shared")):
        if side=="W" and a=="shared":continue
        path=path_for(side,name,a)
        if not path.exists():
            expr,factor,diag=compile_conditional(side,PATTERNS[name],a=="shared")
            dump(path,dict(expression=expr,factor=factor,diagnostics=diag))
    points=np.load(OUT/"positions.npz")["three"][:2]
    records=[];arrays={}
    jobs=list(product((.08,.02,.005,.001),range(2),("W","C"),("SSI","ISS","SSS"),(-1.5,0.,1.5)))
    with progress.task("R3 ordered Gaussian limit and endpoint controls",total=len(jobs),unit="settings") as task:
        for eps,pi,side,lawid,alpha in jobs:
            if side=="W" and (lawid!="SSI" or alpha!=0):task.advance();continue
            law=BYID[lawid];point=points[pi]
            values=[]
            for order,tail,irscale in ((24,60,100),(40,60,100),(40,80,200)):
                evaluator=LabelledGaussian(point,law,alpha,ir=eps/irscale,uv=tail/eps,epsilon=eps,regulator="symmetric",order=order)
                current=[]
                for name in names:
                    a="shared" if side=="C" and law.amplitudes=="shared" else "independent"
                    record=normalized_record(side,name,a,lawid)
                    current.append(evaluator.evaluate_labelled(record))
                values.append(current)
            values=np.asarray(values);refs=np.array([reference(name,point[:len(PATTERNS[name])]) for name in names])
            factors=np.array([scale(name,point[:len(PATTERNS[name])]) for name in names])
            key=f"{side}_{lawid}_a{alpha:g}_e{eps:g}_p{pi}"
            arrays[key]=values;arrays[key+"_reference"]=refs
            records.append(dict(side=side,law=lawid,alpha=alpha,epsilon_B=eps,point=pi,names=names,
                scaled_error=abs((values[-1]-refs)*factors)/np.sqrt(2),
                scaled_quadrature_change=abs((values[1]-values[0])*factors)/np.sqrt(2),
                scaled_endpoint_change=abs((values[2]-values[1])*factors)/np.sqrt(2)))
            task.advance()
            np.savez_compressed(OUT/"continuum_values.npz",**arrays)
            jwrite(OUT/"continuum_checks.json",dict(records=records,limits="L analytically infinite; at each epsilon compare (ir=eps/100,uv=60/eps) against (eps/200,80/eps); then decrease epsilon"))

def validate(progress,workers=4,regulators=("R3",)):
    names=[n for n in PATTERNS if len(PATTERNS[n])==2]
    protocol=freeze();build(names,progress)
    data=np.load(OUT/"positions.npz");positions=np.r_[data["primary"],data["validation"]]
    for regulator in regulators:
        frozen=OUT/(regulator+"_selected.json");frozen_hash=sha(frozen)
        records=json.loads(frozen.read_text())["records"]
        configs=[(r["alpha"],r["epsilon_B"]) for r in records]+[(a,protocol["matched_epsilon"][regulator]) for a in (0,.5,1)]
        configs,low,_=batch_run(configs,regulator,positions,names,regulator+"_selected_order24",progress,workers,24)
        _,high,folder=batch_run(configs,regulator,positions,names,regulator+"_selected_order40",progress,workers,40)
        refs={name:np.array([reference(name,p) for p in positions]) for name in names}
        np.savez_compressed(OUT/(regulator+"_selected_predictions.npz"),configs=configs,positions=positions,
            **{k+"_coefficients":v for k,v in high.items()},**{k+"_reference":v for k,v in refs.items()})
        summary=[];matched=[];aux=[]
        for row in records:
            key=row["side"]+"_TT_"+row["law"]
            ci=np.where((configs[:,0]==row["alpha"])&(configs[:,1]==row["epsilon_B"]))[0].item()
            coefficient=high[key][:,ci];width=row["L"]
            prediction=np.polynomial.polynomial.polyval(1/width,coefficient)
            coarse=np.polynomial.polynomial.polyval(1/width,low[key][:,ci])
            factor=(positions[:,0]-positions[:,1])**4/.9
            record=dict(row,selection_error_order40=float(np.sqrt(np.mean(abs(prediction[:64]*factor[:64]-1)**2))),
                validation_error=float(np.sqrt(np.mean(abs(prediction[64:]*factor[64:]-1)**2))),
                sensitivity_selection=float(np.sqrt(np.mean(abs((prediction[:64]-coarse[:64])*factor[:64])**2))),
                sensitivity_validation=float(np.sqrt(np.mean(abs((prediction[64:]-coarse[64:])*factor[64:])**2))),
                gaussian_bias_selection=float(np.sqrt(np.mean(abs(coefficient[0,:64]*factor[:64]-1)**2))),
                finite_width_departure_selection=float(np.sqrt(np.mean(abs((prediction[:64]-coefficient[0,:64])*factor[:64])**2))),
                configuration_index=ci)
            summary.append(record)
            for name in names:
                k=row["side"]+"_"+name+"_"+row["law"]
                v=np.polynomial.polynomial.polyval(1/width,high[k][:,ci])
                scales=scale(name,positions)/np.sqrt(2)
                errors=(v-refs[name])*scales
                aux.append(dict(side=row["side"],law=row["law"],L=width,name=name,
                    selection_scaled_rms=float(np.sqrt(np.mean(abs(errors[:64])**2))),
                    validation_scaled_rms=float(np.sqrt(np.mean(abs(errors[64:])**2)))))
        for side in ("W","C"):
            for law in laws(side):
                for alpha,width in product((0,.5,1),WIDTHS[regulator]):
                    ci=np.where((configs[:,0]==alpha)&(configs[:,1]==protocol["matched_epsilon"][regulator]))[0].item()
                    coefficient=high[side+"_TT_"+law.id][:,ci]
                    v=np.polynomial.polynomial.polyval(1/width,coefficient)
                    factor=(positions[:,0]-positions[:,1])**4/.9
                    matched.append(dict(side=side,law=law.id,L=width,alpha=alpha,epsilon_B=protocol["matched_epsilon"][regulator],
                        selection_error=float(np.sqrt(np.mean(abs(v[:64]*factor[:64]-1)**2))),
                        validation_error=float(np.sqrt(np.mean(abs(v[64:]*factor[64:]-1)**2)))))
        assert sha(frozen)==frozen_hash
        jwrite(OUT/(regulator+"_validation.json"),dict(selected=summary,matched=matched,auxiliary=aux,
            selected_parameters_sha256=frozen_hash,high_order_bank=str(folder),orders=[24,40],
            scale="TT relative error; auxiliary independently scaled by complex engineering factor /sqrt(2); no division by zero references"))

def validate_three(progress,workers=3,regulators=("R3",)):
    build(["TTT","J1J2J3"],progress)
    positions=np.load(OUT/"positions.npz")["three"]
    for regulator in regulators:
        frozen=OUT/(regulator+"_selected.json");digest=sha(frozen);records=json.loads(frozen.read_text())["records"]
        configs=[(r["alpha"],r["epsilon_B"]) for r in records]
        configs,low,_=batch_run(configs,regulator,positions,["TTT","J1J2J3"],regulator+"_three_order24",progress,workers,24)
        _,high,_=batch_run(configs,regulator,positions,["TTT","J1J2J3"],regulator+"_three_order40",progress,workers,40)
        refs={name:np.array([reference(name,p) for p in positions]) for name in ("TTT","J1J2J3")}
        np.savez_compressed(OUT/(regulator+"_three_predictions.npz"),configs=configs,positions=positions,
            **high,**{k+"_reference":v for k,v in refs.items()})
        rows=[]
        for row in records:
            ci=np.where((configs[:,0]==row["alpha"])&(configs[:,1]==row["epsilon_B"]))[0].item()
            for name in refs:
                key=row["side"]+"_"+name+"_"+row["law"]
                value=np.polynomial.polynomial.polyval(1/row["L"],high[key][:,ci])
                coarse=np.polynomial.polynomial.polyval(1/row["L"],low[key][:,ci])
                factor=scale(name,positions)/np.sqrt(2)
                rows.append(dict(side=row["side"],law=row["law"],L=row["L"],name=name,
                    scaled_rms=float(np.sqrt(np.mean(abs((value-refs[name])*factor)**2))),
                    scaled_sensitivity=float(np.sqrt(np.mean(abs((value-coarse)*factor)**2)))))
        assert sha(frozen)==digest
        jwrite(OUT/(regulator+"_three_checks.json"),dict(records=rows,selected_parameters_sha256=digest,orders=[24,40]))

def smoke(progress):
    protocol=freeze();build(["TT"],progress)
    pairs=np.load(OUT/"positions.npz")["primary"][:2]
    results=[]
    for side in ("W","C"):
        law=BYID["SSI"]
        values,_=evaluate(side,"TT",law,pairs,[0,.5,1],protocol["matched_epsilon"]["R3"],"R3",order=24)
        previous=independent_readout(side, "TT", OUT)
        expected=[]
        for point in pairs:
            radial=SharingRadial([0,.5,1],point,ir=.01,uv=1000,epsilon=protocol["matched_epsilon"]["R3"],regulator="symmetric",order=24)
            v,_=evaluate_dag(previous["graph"],radial);expected.append(v*previous["factor"])
        expected=np.stack(expected,axis=-1)
        error=float(np.max(abs(values-expected)))
        np.testing.assert_allclose(values,expected,rtol=3e-12,atol=2e-8)
        residuals=[]
        for width in (64,256,1024,4096):
            a=np.polynomial.polynomial.polyval(1/width,values)
            b=np.polynomial.polynomial.polyval(1/width,expected)
            residuals.append(float(np.max(abs((a-b)*(pairs[:,0]-pairs[:,1])**4/.9))))
        results.append(dict(side=side,baseline_coefficient_max_difference=error,
            baseline_dimensionless_prediction_difference=residuals,shape=values.shape))
    jwrite(OUT/"smoke.json",results)

def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","smoke","compile","search","validate","three","continuum","checks","elementary","report","boundary","native-smoke","all","cache-smoke"))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--names",nargs="+",choices=tuple(PATTERNS),default=list(PATTERNS))
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--regulators",nargs="+",choices=tuple(REGULATORS),default=["R3"])
    args=parser.parse_args();OUT=args.output.resolve()
    OUT.mkdir(exist_ok=True)
    run=progress_run("NN-WZW sharing choices",args.stage+"; fixed readouts; CPU")
    with run as progress:
        if args.stage=="freeze":freeze()
        elif args.stage=="smoke":smoke(progress)
        elif args.stage=="compile":freeze();build(args.names,progress)
        elif args.stage=="search":search(progress,args.workers,args.regulators)
        elif args.stage=="validate":validate(progress,args.workers,args.regulators)
        elif args.stage=="three":validate_three(progress,args.workers,args.regulators)
        elif args.stage=="continuum":continuum_checks(progress)
        elif args.stage=="checks":
            from sharing_checks import run_checks,budget_supplement,search_basin_audit
            run_checks(progress);budget_supplement();search_basin_audit()
        elif args.stage=="elementary":
            from sharing_checks import elementary_checks
            elementary_checks(progress)
        elif args.stage=="report":
            from sharing_report import generate
            generate()
        elif args.stage=="boundary":
            from sharing_checks import boundary_checks
            boundary_checks(progress,args.workers)
        elif args.stage=="native-smoke":
            from sharing_checks import native_checks
            native_checks(progress)
        elif args.stage=='cache-smoke':
            freeze();point=np.load(OUT/'positions.npz')['primary'][:1]
            configs,first,folder=batch_run([(0.,.02),(.5,.02)],'R3',point,['TT'],'execution_fingerprint_smoke',progress,1,24)
            _,second,folder2=batch_run(configs,'R3',point,['TT'],'execution_fingerprint_smoke',progress,1,24)
            assert folder==folder2 and all(np.array_equal(first[k],second[k]) for k in first)
            exact,_=evaluate('C','TT',BYID['SSI'],point,[0.,.5],.02,'R3',24)
            np.testing.assert_allclose(first['C_TT_SSI'],exact,rtol=2e-12,atol=1e-8)
            jwrite(OUT/'cache_smoke.json',dict(execution_digest=execution_digest(),batch=str(folder),
                cached_arrays_identical=True,direct_radial_comparison_passed=True))
        elif args.stage=='all':
            from sharing_checks import native_checks,elementary_checks,run_checks,budget_supplement,search_basin_audit,boundary_checks
            search(progress,args.workers,tuple(REGULATORS));validate(progress,args.workers,tuple(REGULATORS))
            build(['TTT','J1J2J3'],progress);native_checks(progress)
            validate_three(progress,min(3,args.workers),tuple(REGULATORS));continuum_checks(progress)
            elementary_checks(progress);run_checks(progress);budget_supplement();search_basin_audit();boundary_checks(progress,args.workers)
            from sharing_report import generate
            generate()
    if args.stage in ('report','all'):
        paths=[p for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json']
        jwrite(OUT/'manifest.json',dict(files=[dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=sha(p)) for p in paths],
            scope='All retained new study files at completion. Prior campaigns untouched.'))

if __name__ in ('__main__','__mp_main__'):
    sys.modules.setdefault('sharing_study',sys.modules[__name__])
if __name__=="__main__":main()
