"""Existing exact pair-partition graph with bounded, rebuildable work caches.

All contractions, Fourier rules and falling-factorial coefficients are reused.
The output sums are accumulated with exact rational coefficients. Compaction
retains every live contribution and discards only dead operations and caches.
"""
import gzip
import hashlib
import json
import pickle
from pathlib import Path
import time

import pair_block_graph as reference
import shared_coefficients as core
from dag_engine import ArithmeticGraph, _prune
from checkpoint_moments import BoundedWriter, StorageLimit
from packed_pair_recipes import feature_recipe


class CompactPairBuilder(reference.PairGraphBuilder):
    def __init__(self, insertions, max_nodes):
        super().__init__(insertions)
        self.max_nodes=max_nodes

    def intern(self, node):
        if node not in self.interned and len(self.nodes)>=self.max_nodes:
            raise MemoryError("Exact frequency-graph node budget reached")
        return super().intern(node)

    def block(self, atoms):
        if any(atom[0] in ("u","v") for atom in atoms):
            return super().block(atoms)
        if atoms not in self.blocks:
            recipe=feature_recipe(atoms,self.observable.insertions,"draft","shared")
            self.blocks[atoms]=self.linear((self.intern(("radial",symbol)),weight)
                                          for symbol,weight in recipe.items())
        return self.blocks[atoms]

    def compact(self, rows):
        keep={0,1};stack=[node for row in rows.values() for node in row]
        while stack:
            node=stack.pop()
            if node in keep:continue
            keep.add(node);item=self.nodes[node]
            if item[0]=="linear":stack.extend(child for child,_ in item[1])
            elif item[0]=="product":stack.extend(item[1:])
        remap={node:index for index,node in enumerate(sorted(keep))}
        nodes=[]
        for node in sorted(keep):
            item=self.nodes[node]
            if item[0]=="linear":item=("linear",tuple((remap[child],weight) for child,weight in item[1]))
            elif item[0]=="product":item=("product",remap[item[1]],remap[item[2]])
            nodes.append(item)
        self.nodes=nodes;self.interned={node:index for index,node in enumerate(nodes)}
        if len(self.interned)!=len(nodes):raise AssertionError("Literal frequency remapping introduced aliases")
        self.blocks={key:remap[node] for key,node in self.blocks.items() if node and node in remap}
        self.pair_partitions={key:tuple(remap[node] for node in values)
            for key,values in self.pair_partitions.items() if all(node in remap for node in values)}
        # Cached node identifiers must never survive an identifier remapping.
        reference.PairGraphBuilder.block_pairs.cache_clear()
        return {key:{remap[node]:weight for node,weight in row.items()} for key,row in rows.items()}

    def collect(self, row, node, coefficient):
        """Collect linear operations exactly, retaining products as factors."""
        pending=[(node,coefficient)]
        while pending:
            child,weight=pending.pop()
            item=self.nodes[child]
            if item[0]=="linear":
                pending.extend((grandchild,core.multiply_coefficient(weight,other))
                               for grandchild,other in item[1])
            elif child and weight!=core.ZERO:
                value=core.add_coefficient(row.get(child,core.ZERO),weight)
                if value!=core.ZERO:row[child]=value
                else:row.pop(child,None)


def save_restart(directory,context,builder,rows,completed,compactions,budget):
    if directory is None:return
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    target=directory/f"frequency_{compactions%2}.pkl.gz"
    temporary=target.with_suffix(target.suffix+".building")
    state=dict(context=context,nodes=builder.nodes,blocks=builder.blocks,
        pair_partitions=builder.pair_partitions,rows=rows,completed=completed,compactions=compactions)
    try:
        with temporary.open("wb") as raw:
            with gzip.GzipFile(fileobj=BoundedWriter(raw,budget),mode="wb",compresslevel=1) as stream:
                pickle.dump(state,stream,protocol=5)
        temporary.replace(target)
    except StorageLimit:
        temporary.unlink(missing_ok=True)
        return
    record=dict(context=context,file=target.name,completed=completed,compactions=compactions,
        nodes=len(builder.nodes),compressed_bytes=target.stat().st_size,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    metadata=target.with_suffix(target.suffix+".json")
    pending=metadata.with_suffix(metadata.suffix+".building")
    pending.write_text(json.dumps(record),encoding="utf-8")
    pending.replace(metadata)


def compile_pairs(expression,insertions,reporter=None,*,max_nodes=32000000,
                  threshold=2000000,checkpoint_directory=None,context=None,
                  checkpoint_budget=128*1024**2):
    started=time.perf_counter();builder=CompactPairBuilder(insertions,max_nodes)
    degree=max((len(groups) for groups in expression),default=1)
    # Keep the existing feature-block basis until the end. Applying the same
    # falling-factorial transform separately to every input word creates many
    # duplicate outer linear nodes and hides exact Fourier cancellations.
    rows={}
    completed=compactions=0
    context=dict(context or {},insertions=insertions,execution="packed-live-frequency-v2-feature-count-basis",
        execution_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if checkpoint_directory is not None:
        candidates=[]
        for path in Path(checkpoint_directory).glob("frequency_*.pkl.gz.json"):
            try:record=json.loads(path.read_text())
            except (FileNotFoundError,json.JSONDecodeError):continue
            if record["context"]==context:candidates.append((record["completed"],path,record))
        if candidates:
            _,path,record=max(candidates,key=lambda row:row[0])
            source=path.parent/record["file"]
            if hashlib.sha256(source.read_bytes()).hexdigest()!=record["sha256"]:
                raise IOError("Frequency restart hash changed")
            with gzip.open(source,"rb") as stream:state=pickle.load(stream)
            if state["context"]!=context:raise IOError("Frequency restart context changed")
            if len(state["nodes"])>max_nodes:raise MemoryError("Frequency restart exceeds node guard")
            builder.nodes=state["nodes"];builder.interned={node:index for index,node in enumerate(builder.nodes)}
            builder.blocks=state["blocks"];builder.pair_partitions=state["pair_partitions"]
            rows=state["rows"];completed=state["completed"];compactions=state["compactions"]
            del state
    next_compaction=max(threshold,int(1.5*len(builder.nodes)));last_report=time.monotonic()
    iterator=list(expression.items());total=len(iterator)
    def checkpoint():
        save_restart(checkpoint_directory,context,builder,rows,completed,compactions,checkpoint_budget)
    try:
        for index in range(completed,total):
            groups,coefficient=iterator[index]
            if any(len(pattern)!=2 for pattern in groups):raise ValueError("Covariance pairs are required")
            for attempt in range(2):
                try:
                    values=builder.products_by_count(reference.counts_key(groups))
                    break
                except MemoryError:
                    rows=builder.compact(rows);compactions+=1;checkpoint()
                    if attempt:raise
            pair_degree=len(groups)
            for blocks,node in enumerate(values):
                if node:
                    builder.collect(rows.setdefault((pair_degree,blocks),{}),node,coefficient)
            completed=index+1
            if len(builder.nodes)>next_compaction:
                before=len(builder.nodes);rows=builder.compact(rows);compactions+=1
                next_compaction=max(threshold,int(1.5*len(builder.nodes)))
                checkpoint()
                if reporter:reporter.write("Compact exact frequency graph",completed=completed,total=total,
                    unit="patterns",nodes_before=before,retained_nodes=len(builder.nodes),compactions=compactions)
            now=time.monotonic()
            if reporter and (now-last_report>=15. or completed==total):
                reporter.write("Freeze live covariance-pair graph",completed=completed,total=total,
                    unit="patterns",live_nodes=len(builder.nodes),compactions=compactions)
                last_report=now
        # A final restart preserves every processed term even if output-node
        # allocation encounters the guard. It contains no continuum benchmark.
        rows=builder.compact(rows);compactions+=1;checkpoint()
        output_terms=[[] for _ in range(max(1,degree))]
        for (pair_degree,blocks),row in sorted(rows.items()):
            root=builder.linear(row.items())
            for j,weight in enumerate(core.falling_coefficients(pair_degree,blocks)):
                if root and weight:output_terms[j].append((root,(core.F(weight),core.F(0))))
        outputs=tuple(builder.linear(terms) for terms in output_terms)
        nodes,outputs,references=_prune(builder.nodes,outputs)
        return ArithmeticGraph(nodes,outputs,references,dict(insertions=insertions,sharing="shared",
            ghost_convention="draft",scalar_phases="shared",
            algorithm="conditional-Gaussian-pair-multiset-partitions-v1; exact feature-count collection and live-root compaction",
            nodes=len(nodes),build_seconds=time.perf_counter()-started,compactions=compactions,
            resumed_patterns=(max(candidates,key=lambda row:row[0])[0] if checkpoint_directory is not None and candidates else 0),
            exact_zero_degrees=[i for i,root in enumerate(outputs) if nodes[root][0]=="zero"]))
    finally:
        reference.PairGraphBuilder.block_pairs.cache_clear()


def canonical_outputs(graph,forms):
    """Exact structural identities up to commutative sums/products, without hashes."""
    ids=[];definitions=[None]*len(forms)
    for value,index in forms.items():definitions[index]=value
    def intern(value):
        if value not in forms:
            forms[value]=len(forms);definitions.append(value)
        return forms[value]
    zero=intern(("zero",));one=intern(("one",))
    for item in graph.nodes:
        if item[0] in ("zero","one","radial"):node=intern(item)
        elif item[0]=="linear":
            row={}
            for child,weight in item[1]:
                canonical=ids[child];definition=definitions[canonical]
                if definition[0]=="linear":
                    for nested,other in definition[1]:
                        core._add_term(row,nested,core.multiply_coefficient(weight,other))
                else:core._add_term(row,canonical,weight)
            terms=tuple(sorted((child,weight) for child,weight in row.items() if weight!=core.ZERO))
            node=zero if not terms else terms[0][0] if len(terms)==1 and terms[0][1]==core.ONE else intern(("linear",terms))
        else:
            left,right=ids[item[1]],ids[item[2]]
            node=zero if zero in (left,right) else right if left==one else left if right==one else intern(("product",*sorted((left,right))))
        ids.append(node)
    return tuple(ids[root] for root in graph.outputs)
