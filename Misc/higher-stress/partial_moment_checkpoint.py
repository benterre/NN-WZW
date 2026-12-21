"""Small exact restart records inside a long Gaussian-species elimination.

Only execution state is serialized: the same live input/output roots, nodes,
Gaussian-pair kernels and next monomial index. Memoization is rebuildable and
is deliberately omitted. Existing complete-species checkpoints remain intact.
"""
from pathlib import Path
import json
import lzma
import pickle
import sys

from cached_moment_engine import CachedMomentCircuit
from checkpoint_moments import BoundedWriter, StorageLimit
from checkpoint_moments import save_json, sha


def save_partial(reducer, species, root, accumulated, monomials, next_index,
                 surviving, compactions, peak,pending_terms=None):
    directory=Path(reducer.checkpoint_directory)
    target=directory/"partial_species.pkl.xz"
    building=target.with_suffix(target.suffix+".building")
    engine=reducer.engine
    state=dict(context=reducer.context,species=species,completed_before=len(reducer.diagnostics),
        root=root,accumulated=accumulated,monomials=monomials,next_index=next_index,
        pending_terms=tuple((pending_terms or {}).items()),accumulation_format="pending-roots-v1",
        surviving=surviving,compactions=compactions,peak=peak,nodes=engine.nodes,
        dependencies=engine.dependencies,species_bits=engine.species_bits,lambdas=engine.lambdas,
        kernels=reducer.kernels,kernel_patterns=reducer.kernel_patterns,kernel_serial=reducer.kernel_serial)
    try:
        with building.open("wb") as stream:
            with lzma.LZMAFile(BoundedWriter(stream,reducer.checkpoint_budget),"wb",preset=1) as compressed:
                pickle.dump(state,compressed,protocol=5)
        building.replace(target)
    except StorageLimit:
        if building.exists():building.unlink()
        return False
    save_json(target.with_suffix(target.suffix+".json"),dict(context=reducer.context,
        species=species,completed_before=state["completed_before"],completed_monomials=next_index,
        total_monomials=len(monomials),nodes=len(engine.nodes),sha256=sha(target),
        pending_roots=len(pending_terms or {}),
        pending_multiplicity=(None if getattr(reducer,"flatten_summands",False)
                              else sum((pending_terms or {}).values())),
        pending_exact_weight_sum=str(sum((pending_terms or {}).values())),
        compressed_bytes=target.stat().st_size))
    return True


def restore_partial(reducer,species):
    target=Path(reducer.checkpoint_directory)/"partial_species.pkl.xz"
    metadata=target.with_suffix(target.suffix+".json")
    if not target.exists() or not metadata.exists():return None
    record=json.loads(metadata.read_text())
    if (record["context"]!=reducer.context or record["species"]!=species
            or record["completed_before"]!=len(reducer.diagnostics)):
        return None
    if sha(target)!=record["sha256"]:raise IOError("Partial exact-checkpoint hash changed")
    with lzma.open(target,"rb") as stream:state=pickle.load(stream)
    if state["context"]!=reducer.context:raise ValueError("Partial checkpoint context differs")
    if state.get("accumulation_format","single-root-v1") not in ("single-root-v1","pending-roots-v1"):
        raise ValueError("Unsupported exact accumulation format")
    old=reducer.engine
    if len(state["nodes"])>old.max_nodes:
        raise MemoryError("Partial exact checkpoint exceeds the requested node guard")
    engine=CachedMomentCircuit(max_nodes=old.max_nodes,max_dependency_bytes=old.max_dependency_bytes,
                               polynomial_cache_terms=reducer.polynomial_cache_terms)
    engine.kernel_product_limit=reducer.kernel_expansion_limit
    engine.nodes,engine.dependencies=state["nodes"],state["dependencies"]
    engine.ids={node:index for index,node in enumerate(engine.nodes)}
    engine.species_bits,engine.lambdas=state["species_bits"],state["lambdas"]
    engine.memberships=sum(mask.bit_count() for mask in engine.dependencies)
    engine.dependency_bytes=sum(sys.getsizeof(mask) for mask in engine.dependencies[2:])
    reducer.engine=engine
    reducer.kernels,reducer.kernel_patterns=state["kernels"],state["kernel_patterns"]
    reducer.kernel_serial=state["kernel_serial"]
    reducer.wick.cache_clear();reducer.positioned.cache_clear()
    reducer.partial_restarts=getattr(reducer,"partial_restarts",0)+1
    state["restored"]=True
    return state
