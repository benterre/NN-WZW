"""Bound memory inside one exact Gaussian-species elimination.

The project's reducer already compacts after each species. High-point moments
can fill the node budget *during* one species, although most temporary
coefficient nodes are dead. This adapter applies the same exact remapping to
the input and accumulated output roots between coefficient batches. No term,
contraction, field or inverse-width power is discarded.
"""
from __future__ import annotations

from functools import lru_cache
from collections import Counter,defaultdict
import time
import gc
import sys
from cached_moment_engine import CachedCheckpointReducer,CachedMomentCircuit,PolynomialCache
import moment_circuit
from partial_moment_checkpoint import save_partial,restore_partial


class StreamedCheckpointReducer(CachedCheckpointReducer):
    def __init__(self,*args,streaming_threshold=500000,kernel_expansion_limit=4096,
                 maximum_overlap=False,coefficient_cache_terms=1000000,
                 flatten_summands=False,partial_checkpoint_interval=120.,**kwargs):
        if partial_checkpoint_interval<=0:raise ValueError("Checkpoint interval must be positive")
        self.partial_checkpoint_interval=partial_checkpoint_interval
        self.flatten_summands=flatten_summands
        self.maximum_overlap=maximum_overlap
        self.coefficient_cache_terms=coefficient_cache_terms
        if maximum_overlap:kwargs["elimination_order"]="minimum-overlap"
        self.streaming_threshold=streaming_threshold
        self.kernel_expansion_limit=kernel_expansion_limit
        self.compactions_within_species=0
        super().__init__(*args,**kwargs)
        self.engine.kernel_product_limit=kernel_expansion_limit
        # Keep the independent bitmask guard consistent with the explicitly
        # selected node budget. This allocates no array or extra nodes; the
        # actual graph remains bounded by max_nodes and live-root compaction.
        self.engine.max_dependency_bytes=max(self.engine.max_dependency_bytes,
                                             64*self.engine.max_nodes)

    def minimum_overlap(self,remaining):
        if not self.maximum_overlap:return super().minimum_overlap(remaining)
        # Same exact Gaussian integrals, opposite scheduling heuristic: remove
        # the most coupled bank before many low-coupling kernels accumulate.
        # This is tested against the complete saved TTT polynomial before use.
        engine=self.engine
        absent=remaining.difference(engine.species_bits)
        if absent:return min(absent)
        overlaps=Counter();occurrences=Counter()
        for node,mask in zip(engine.nodes,engine.dependencies):
            if mask:occurrences[mask]+=1
            if node[0]=="product":
                overlap=engine.dependencies[node[1]]&engine.dependencies[node[2]]
                if overlap:overlaps[overlap]+=1
        bits={engine.species_bits[sid]:sid for sid in remaining}
        costs={sid:[0,0] for sid in remaining}
        for kind,counts in enumerate((overlaps,occurrences)):
            for mask,count in counts.items():
                while mask:
                    bit=mask&-mask;sid=bits.get(bit)
                    if sid is not None:costs[sid][kind]+=count
                    mask^=bit
        return max(remaining,key=lambda sid:(*costs[sid],sid))

    def restore(self):
        result=super().restore()
        self.engine.kernel_product_limit=self.kernel_expansion_limit
        return result

    def compact_roots(self,roots):
        """The existing exact compaction, retaining every explicitly live root."""
        old=self.engine;keep={0,1};stack=list(roots)
        while stack:
            node=stack.pop()
            if node in keep:continue
            keep.add(node);item=old.nodes[node]
            if item[0]=="linear":stack.extend(child for child,_ in item[1])
            elif item[0]=="product":stack.extend(item[1:])
        new=CachedMomentCircuit(max_nodes=old.max_nodes,max_dependency_bytes=old.max_dependency_bytes,
                                polynomial_cache_terms=self.polynomial_cache_terms)
        new.kernel_product_limit=self.kernel_expansion_limit
        new.lambdas=old.lambdas.copy()
        # This is a strictly increasing renumbering of an already interned
        # acyclic graph. Copy each operation literally: calling mul/linear
        # here repeats polynomial normalization for millions of unchanged
        # nodes and can allocate another large temporary circuit. The
        # monotone map preserves all canonical child/factor orderings.
        ordered=sorted(keep);remap={node:index for index,node in enumerate(ordered)}
        nodes=[]
        for node in ordered:
            item=old.nodes[node]
            if item[0]=="linear":
                item=("linear",tuple((remap[child],weight) for child,weight in item[1]))
            elif item[0]=="product":item=("product",remap[item[1]],remap[item[2]])
            nodes.append(item)
        new.nodes=nodes;new.ids={item:index for index,item in enumerate(nodes)}
        if len(new.ids)!=len(nodes):raise AssertionError("Literal graph remapping introduced an alias")
        new.dependencies=[old.dependencies[node] for node in ordered]
        new.species_bits=old.species_bits.copy()
        new.memberships=sum(mask.bit_count() for mask in new.dependencies)
        new.dependency_bytes=sum(sys.getsizeof(mask) for mask in new.dependencies[2:])
        if new.dependency_bytes>new.max_dependency_bytes:
            raise MemoryError("Compacted exact graph exceeds the bitmask guard")
        self.kernels={signature:remap[node] for signature,node in self.kernels.items() if node in keep}
        self.kernel_patterns={remap[node]:pattern for node,pattern in self.kernel_patterns.items() if node in keep}
        self.engine=new
        self.last_remap=remap
        self.wick.cache_clear();self.positioned.cache_clear()
        return tuple(remap[root] for root in roots)

    def compact(self,root):
        result=self.compact_roots((root,))[0]
        self.last_remap={}
        # Recursive coefficient closures are no longer needed at a species
        # boundary. Release their old workspace before the next elimination.
        gc.collect()
        return result

    def reduce(self,roots,reporter=None):
        self.worker_reporter=reporter
        return super().reduce(roots,reporter=reporter)

    def expand_kernels(self,root,max_terms=1000000):
        """Existing exact export recurrence with bounded memoization.

        Cache eviction recomputes a polynomial; it never removes its terms.
        Exact cancellations are removed as soon as they occur. Holding the
        two children locally avoids repeated expansion of an uncached child
        during a product convolution.
        """
        engine=self.engine;F=moment_circuit.F
        cache=PolynomialCache(self.polynomial_cache_terms)

        def expand(node):
            if node in cache:return cache[node]
            cache.misses+=1
            item=engine.nodes[node]
            if item[0]=="constant":result={():item[1]} if item[1] else {}
            elif item[0]=="kernel":result={(node,):F(1)}
            else:
                answer={}
                def add(monomial,value):
                    updated=answer.get(monomial,F(0))+value
                    if updated:answer[monomial]=updated
                    else:answer.pop(monomial,None)
                if item[0]=="linear":
                    for child,weight in item[1]:
                        for monomial,value in expand(child).items():add(monomial,weight*value)
                        if len(answer)>4*max_terms:
                            raise MemoryError("Exact export temporary-polynomial budget reached")
                elif item[0]=="product":
                    left,right=expand(item[1]),expand(item[2])
                    for a,value in left.items():
                        for b,other in right.items():add(tuple(sorted(a+b)),value*other)
                        if len(answer)>4*max_terms:
                            raise MemoryError("Exact export temporary-polynomial budget reached")
                else:raise ValueError("An amplitude field remains in the reduced expression")
                if len(answer)>max_terms:
                    raise MemoryError("Conditional-kernel polynomial budget reached")
                result=answer
            cache[node]=result
            return result
        result=expand(root)
        self.export_cache_info=cache.info()
        return result

    def integrate_species(self,root,species):
        """The existing support/coefficient recurrence with live-root compaction."""
        engine=self.engine
        unit_support=frozenset(((),))

        def support(node):
            if not engine.has_species(node,species):return unit_support
            if node not in support_cache:support_cache[node]=support_value(node)
            return support_cache[node]

        def support_value(node):
            if not engine.has_species(node,species):return frozenset(((),))
            item=engine.nodes[node]
            if item[0]=="field":return frozenset(((item[1],),))
            if item[0]=="linear":
                result=set().union(*(support(child) for child,_ in item[1]))
            else:
                result=set()
                for a in support(item[1]):
                    for b in support(item[2]):
                        result.add(tuple(sorted(a+b)))
                        if len(result)>self.max_local_terms:raise MemoryError("Local Gaussian support budget reached")
            if len(result)>self.max_local_terms:raise MemoryError("Local Gaussian support budget reached")
            return frozenset(result)

        def subtract(target,selected):
            tail=list(target)
            for atom in selected:
                try:tail.remove(atom)
                except ValueError:return None
            return tuple(tail)

        def coefficient(node,monomial):
            # Structural zeros and trivial leaves are cheap. Memoizing them
            # across every target monomial otherwise creates a very large
            # mostly-empty table in higher moments.
            if monomial not in support(node):return 0
            if not engine.has_species(node,species):return node
            if engine.nodes[node][0]=="field":return 1
            key=node,monomial
            if key not in coefficient_cache:coefficient_cache[key]=coefficient_value(node,monomial)
            return coefficient_cache[key]

        def coefficient_value(node,monomial):
            item=engine.nodes[node]
            if item[0]=="linear":return engine.linear((coefficient(child,monomial),weight) for child,weight in item[1])
            a,b=item[1:];terms=[]
            for left in support(a):
                right=subtract(monomial,left)
                if right is not None and right in support(b):
                    terms.append((engine.mul(coefficient(a,left),coefficient(b,right)),moment_circuit.F(1)))
            return engine.linear(terms)

        support_cache={};coefficient_cache={}

        def compact_current():
            nonlocal root,accumulated,engine,support_cache,coefficient_cache,pending
            keys=list(pending)
            mapped=self.compact_roots((root,accumulated,*keys));engine=self.engine
            root,accumulated=mapped[:2]
            updated=Counter()
            for node,count in zip(mapped[2:],(pending[key] for key in keys)):updated[node]+=count
            pending=Counter({node:weight for node,weight in updated.items() if weight})
            remap=self.last_remap
            # Cached supports contain field tuples, not node IDs. Preserve
            # entries for live input nodes. Preserve coefficient memoization
            # only if both its input and output survived the exact remapping.
            # No cached value is made live merely to retain a memoization entry.
            support_cache={remap[node]:value for node,value in support_cache.items() if node in remap}
            coefficient_cache={(remap[node],monomial):remap[value]
                for (node,monomial),value in coefficient_cache.items() if node in remap and value in remap}
            self.last_remap={}

        partial=restore_partial(self,species)
        if partial:
            engine=self.engine;root=partial["root"];accumulated=partial["accumulated"]
            monomials=partial["monomials"];surviving=partial["surviving"]
            start=partial["next_index"];local_compactions=partial["compactions"]
            peak=partial["peak"]
            pending=Counter(dict(partial.get("pending_terms",())))
            # The restored engine owns the graph. Do not retain another full
            # copy through this state dictionary after later compactions.
            del partial
        else:
            monomials=sorted(support(root));accumulated=0;surviving=0;start=0
            local_compactions=0;peak=len(engine.nodes)
            pending=Counter()

        def add_pending(node,weight=1):
            # Linear nodes are already flat in MomentCircuit. Merge their
            # exact leaf coefficients directly into a sparse accumulator.
            # This exposes cancellation between completed monomials without
            # creating a new, growing running-sum circuit at every step.
            item=engine.nodes[node]
            rows=item[1] if self.flatten_summands and item[0]=="linear" else ((node,1),)
            for child,coefficient in rows:
                value=pending[child]+weight*coefficient
                if value:pending[child]=value
                else:pending.pop(child,None)

        if self.flatten_summands and pending:
            previous_pending=pending;pending=Counter()
            for node,weight in previous_pending.items():add_pending(node,weight)
        threshold=max(self.streaming_threshold,int(1.5*len(engine.nodes)))
        last_save=time.monotonic();last_report=last_save
        cache_peak=0;cache_clears=0

        def checkpoint(next_index):
            return save_partial(self,species,root,accumulated,monomials,next_index,
                                surviving,local_compactions,peak,pending_terms=pending)

        for offset in range(start,len(monomials)):
            index=offset+1;monomial=monomials[offset]
            for attempt in range(2):
                try:
                    moment=self.wick(monomial) if self.mode=="shared" else self.independent_moment(monomial)
                    if moment:
                        term=engine.mul(coefficient(root,monomial),moment)
                        # Keep exact summands as roots. Repeatedly flattening
                        # the complete running sum creates quadratic work and
                        # many large dead prefixes. Combine once at the end.
                        if term:add_pending(term)
                        surviving+=1
                    break
                except MemoryError:
                    if attempt:
                        checkpoint(offset)
                        raise
                    try:compact_current()
                    except MemoryError:
                        checkpoint(offset)
                        raise
                    local_compactions+=1
            peak=max(peak,len(engine.nodes))
            cache_peak=max(cache_peak,len(coefficient_cache))
            if len(coefficient_cache)>self.coefficient_cache_terms:
                # Exact values remain in the circuit. This drops only
                # rebuildable memoization, between completed monomials.
                coefficient_cache.clear();cache_clears+=1
            if len(engine.nodes)>threshold:
                try:compact_current()
                except MemoryError:
                    checkpoint(index)
                    raise
                local_compactions+=1
                threshold=max(self.streaming_threshold,int(1.5*len(engine.nodes)))
            if time.monotonic()-last_save>=self.partial_checkpoint_interval:
                try:compact_current()
                except MemoryError:
                    checkpoint(index)
                    raise
                checkpoint(index);last_save=time.monotonic()
            now=time.monotonic()
            if getattr(self,"worker_reporter",None) and (index%max(1,len(monomials)//20)==0 or now-last_report>=15.):
                # WorkerJournal stays local; the command's single parent
                # Reporter mirrors this completed-work count remotely.
                self.worker_reporter.write("Exact coefficients for "+species,
                    completed=index,total=len(monomials),unit="Gaussian monomials",
                    live_nodes=len(engine.nodes),within_species_compactions=local_compactions)
                last_report=now
        def final_sum():
            return engine.linear([(accumulated,moment_circuit.F(1))]+
                                 [(node,moment_circuit.F(count)) for node,count in pending.items()])
        try:accumulated=final_sum()
        except MemoryError:
            try:compact_current()
            except MemoryError:
                checkpoint(len(monomials))
                raise
            try:accumulated=final_sum()
            except MemoryError:
                checkpoint(len(monomials))
                raise
        support_cache.clear();coefficient_cache.clear()
        self.compactions_within_species+=local_compactions
        self.diagnostics.append(dict(species=species,local_terms=len(monomials),nonzero_local_moments=surviving,
            nodes=len(engine.nodes),peak_nodes_in_species=peak,within_species_compactions=local_compactions,
            resumed_monomials=start,coefficient_cache_peak_entries=cache_peak,
            coefficient_cache_clears=cache_clears,
            flattened_summand_accumulation=self.flatten_summands,
            final_pending_roots=len(pending)))
        return accumulated
