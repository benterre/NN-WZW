"""Exact exchangeable-pool relabelling after conditional Gaussian integration.

Only frequency and phase pool incidence survives the amplitude integral.
Scalar normalization radicals are deterministic and can be moved between
pair factors. Their total product, all incidence, and all rational weights
are preserved. No small term, neuron partition, or observable is dropped.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations,product
import math

@lru_cache(maxsize=4096)
def extract_square(value):
    def integer(n):
        square=1;rest=1;p=2
        while p*p<=n:
            count=0
            while n%p==0:n//=p;count+=1
            square*=p**(count//2)
            if count%2:rest*=p
            p=3 if p==2 else p+2
        return square,rest*n
    a,b=integer(value.numerator);c,d=integer(value.denominator)
    return F(a,c*d),F(b*d)

def normalize_expression(expression,law):
    first=defaultdict(F)
    for labels,coefficient in expression.items():
        assert coefficient[1]==0
        radicand=F(1);pairs=[]
        for atoms,r in labels:
            radicand*=r;new=[]
            for k,sid,d,slot in atoms:
                if k!='s' and law.frequencies=='shared':sid='g0'
                if k=='s' and law.frequencies==law.phases=='shared':sid='b0'
                new.append((k,sid,d,slot))
            pairs.append(tuple(sorted(new)))
        rational,radical=extract_square(radicand)
        first[(tuple(sorted(pairs)),radical)]+=coefficient[0]*rational
    result=defaultdict(F)
    for (pairs,radical),coefficient in first.items():
        if not coefficient:continue
        occurrence=defaultdict(list)
        for atoms in pairs:
            for i,(k,sid,d,slot) in enumerate(atoms):
                other=atoms[1-i]
                occurrence[sid].append((k,d,slot,other[0],other[2],other[3]))
        mapping={};ties=[]
        for family in ('b','g'):
            groups=defaultdict(list)
            for sid,pattern in occurrence.items():
                if sid[0]==family:groups[tuple(sorted(pattern))].append(sid)
            index=0
            for _,ids in sorted(groups.items()):
                targets=[family+str(i) for i in range(index,index+len(ids))];index+=len(ids)
                # Ghost pairs are disconnected incidence components. Ties are
                # identical components, hence their arbitrary order is exact.
                if family=='g' or len(ids)==1:
                    mapping.update(zip(sorted(ids),targets))
                else:ties.append((ids,targets))
        options=[list(permutations(targets)) for _,targets in ties]
        canonical=None
        for selected in product(*options):
            relabel=mapping.copy()
            for (ids,_),targets in zip(ties,selected):relabel.update(zip(ids,targets))
            candidate=tuple(sorted(tuple(sorted((k,relabel[sid],d,slot) for k,sid,d,slot in atoms)) for atoms in pairs))
            if canonical is None or candidate<canonical:canonical=candidate
        labels=tuple((atoms,radical if i==0 else F(1)) for i,atoms in enumerate(canonical))
        result[labels]+=coefficient
    return {k:(F(v),F(0)) for k,v in result.items() if v}

def compile_factorized(expression,insertions,law):
    """Factor independent complete ghost networks before neuron partitions.

    Independent frequencies make each ghost-pair parameter sequence independent
    of every other pair and the entire scalar sector. Common scalar Gaussians
    or phases still couple the scalar sector, which is kept intact. With both
    independent scalar phases and amplitudes, individual scalars also factor.
    """
    import sharing_study as s
    from pair_block_graph import counts_key
    from dag_engine import ArithmeticGraph,_prune
    class FactorizedBuilder(s.SharingGraphBuilder):
        def pair_moment(self,counts):
            if self.law.frequencies!='independent':return super().pair_moment(counts)
            clusters=defaultdict(list)
            for label,n in counts:
                atoms,_=label
                if atoms[0][0]=='s':
                    key=atoms[0][1] if self.law.id=='III' else 'all_scalars'
                else:key=atoms[0][1]
                clusters[key].append((label,n))
            result=(1,)
            for cluster in clusters.values():
                local=super().pair_moment(tuple(sorted(cluster)))
                rows=[[] for _ in range(len(result)+len(local)-1)]
                for i,left in enumerate(result):
                    for j,right in enumerate(local):rows[i+j].append((self.multiply(left,right),(F(1),F(0))))
                result=tuple(self.linear(row) for row in rows)
            return result
    builder=FactorizedBuilder(insertions,law)
    degree=max((len(groups) for groups in expression),default=1)
    rows=[[] for _ in range(max(1,degree))]
    for groups,coefficient in expression.items():
        for i,child in enumerate(builder.pair_moment(counts_key(groups))):
            if child:rows[i].append((child,coefficient))
    nodes,outputs,refs=_prune(builder.nodes,tuple(builder.linear(r) for r in rows))
    return ArithmeticGraph(nodes,outputs,refs,dict(law=law.id,insertions=insertions,
        algorithm='exact-independent-ghost-pair-factorization-v2',
        exact_zero_degrees=[i for i,r in enumerate(outputs) if nodes[r][0]=='zero']))
