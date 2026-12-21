"""Compressed, bounded restart state for long exact amplitude reductions.

Only two rolling symbolic checkpoints are kept. Interning dictionaries and
rebuildable kernel caches are omitted. This is execution state, not a changed
readout or an approximation to a moment. Numerical results stay separate.
"""
import hashlib
import json
import lzma
from pathlib import Path
import pickle
import sys

import numpy as np

from circuit_moments import MomentReducer
from moment_circuit import MomentCircuit
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=json_default) + "\n", encoding="utf-8")
    temporary.replace(path)


class StorageLimit(Exception):
    pass


class BoundedWriter:
    def __init__(self, stream, maximum):
        self.stream, self.maximum, self.count = stream, maximum, 0

    def write(self, data):
        if self.count+len(data) > self.maximum:
            raise StorageLimit("Compressed checkpoint reached its declared storage budget")
        written = self.stream.write(data)
        self.count += written
        return written

    def flush(self):
        self.stream.flush()


class CheckpointReducer(MomentReducer):
    def __init__(self, *args, checkpoint_directory, context, checkpoint_every=8,
                 checkpoint_budget=64*1024**2, resume_checkpoint=None, **kwargs):
        super().__init__(*args, **kwargs)
        if checkpoint_every < 1 or checkpoint_budget < 1:
            raise ValueError("Checkpoint interval and byte budget must be positive")
        self.checkpoint_directory = Path(checkpoint_directory).resolve()
        self.checkpoint_directory.mkdir(parents=True, exist_ok=True)
        self.context = json.loads(json.dumps(context))
        self.checkpoint_every, self.checkpoint_budget = checkpoint_every, checkpoint_budget
        self.resume_checkpoint = Path(resume_checkpoint) if resume_checkpoint else None

    def save_checkpoint(self, root, species, remaining, completed):
        slot = (completed//self.checkpoint_every) % 2
        target = self.checkpoint_directory/f"amplitude_{slot}.pkl.xz"
        building = target.with_suffix(target.suffix+".building")
        engine = self.engine
        state = {"context": self.context, "root": root, "species": species,
                 "remaining": list(remaining), "completed": completed,
                 "nodes": engine.nodes, "dependencies": engine.dependencies,
                 "species_bits": engine.species_bits, "lambdas": engine.lambdas,
                 "kernels": self.kernels, "kernel_patterns": self.kernel_patterns,
                 "kernel_serial": self.kernel_serial, "diagnostics": self.diagnostics}
        try:
            with building.open("wb") as stream:
                bounded = BoundedWriter(stream, self.checkpoint_budget)
                with lzma.LZMAFile(bounded, "wb", preset=1) as compressed:
                    pickle.dump(state, compressed, protocol=5)
            building.replace(target)
        except StorageLimit:
            # Optional restart state must not inflate storage or invalidate an
            # otherwise correct calculation. Never remove a previous checkpoint.
            if building.exists() and building.resolve().parent == self.checkpoint_directory:
                building.unlink()
            save_json(self.checkpoint_directory/"latest_attempt.json", {
                "status": "skipped: compressed byte budget", "completed_species": completed,
                "budget_bytes": self.checkpoint_budget, "context": self.context})
            return None
        record = {"status": "saved", "file": target.name, "sha256": sha(target),
                  "compressed_bytes": target.stat().st_size, "completed_species": completed,
                  "remaining_species": len(remaining), "nodes": len(engine.nodes), "context": self.context}
        save_json(target.with_suffix(target.suffix+".json"), record)
        save_json(self.checkpoint_directory/"latest_attempt.json", record)
        return target

    def restore(self):
        path = self.resume_checkpoint.resolve()
        record = json.loads(path.with_suffix(path.suffix+".json").read_text())
        if record["sha256"] != sha(path) or record["context"] != self.context:
            raise ValueError("Checkpoint hash or frozen readout/law/source context differs")
        with lzma.open(path, "rb") as stream:
            state = pickle.load(stream)
        if state["context"] != self.context:
            raise ValueError("Compressed checkpoint context differs")
        if len(state["nodes"]) > self.engine.max_nodes:
            raise MemoryError("Checkpoint exceeds the requested node budget")
        engine = MomentCircuit(max_nodes=self.engine.max_nodes,
                               max_dependency_bytes=self.engine.max_dependency_bytes)
        engine.nodes, engine.dependencies = state["nodes"], state["dependencies"]
        engine.ids = {node: i for i, node in enumerate(engine.nodes)}
        engine.species_bits, engine.lambdas = state["species_bits"], state["lambdas"]
        engine.memberships = sum(mask.bit_count() for mask in engine.dependencies)
        engine.dependency_bytes = sum(sys.getsizeof(mask) for mask in engine.dependencies[2:])
        self.engine = engine
        self.kernels, self.kernel_patterns = state["kernels"], state["kernel_patterns"]
        self.kernel_serial, self.diagnostics = state["kernel_serial"], state["diagnostics"]
        self.wick.cache_clear(); self.positioned.cache_clear()
        return state["root"], state["species"], set(state["remaining"]), state["completed"]

    def reduce(self, roots, reporter=None):
        if self.resume_checkpoint:
            root, species, remaining, completed = self.restore()
        else:
            root = 1
            for slot, source_root in enumerate(roots):
                root = self.engine.mul(root, self.positioned(source_root, slot))
            species = sorted(self.engine.species_at(root),
                             key=lambda sid: (int(sid[1:].split("_")[0]), sid[0], sid))
            if self.elimination_order == "inner":
                species.reverse()
            elif self.elimination_order == "scalar-first":
                species.sort(key=lambda sid: (sid[0] != "b", -int(sid[1:].split("_")[0]), sid))
            remaining, completed = set(species), 0
        total = len(species)
        task = reporter.task("Resumable Gaussian species", total=total or None, unit="species") if reporter else None
        if task:
            task.update(completed=completed)
        status = "completed"
        try:
            while remaining:
                sid = (self.minimum_overlap(remaining) if self.elimination_order == "minimum-overlap"
                       else next(sid for sid in species if sid in remaining))
                root = self.integrate_species(root, sid)
                root = self.compact(root)
                self.diagnostics[-1]["retained_nodes"] = len(self.engine.nodes)
                remaining.remove(sid); completed += 1
                if task:
                    task.advance()
                if completed % self.checkpoint_every == 0 or not remaining:
                    self.save_checkpoint(root, species, remaining, completed)
            if self.engine.dependencies[root]:
                raise AssertionError("Unintegrated amplitude species remain after restart")
            return root
        except KeyboardInterrupt:
            status = "cancelled"; raise
        except BaseException:
            status = "failed"; raise
        finally:
            if task:
                task.complete() if status == "completed" else task.cancel() if status == "cancelled" else task.fail()
