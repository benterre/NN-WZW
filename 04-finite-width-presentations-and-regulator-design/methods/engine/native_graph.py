"""Native, reference-counted binary64 evaluation of a frozen arithmetic graph.

Only arithmetic is moved to C. The existing Python radial evaluator supplies
the same leaves in the same order, and the graph's ordered rational sums are
unchanged. No target correlator, model formula, or integration rule is imported
here. A prepared plan can be reused at new positions and regulator parameters.

The DLL is built lazily with the existing local GCC, never at import time.
Every result records C/Python/DLL/compiler hashes and the complete flags. This
backend deliberately refuses platforms where the reference uses wider floats.
Run ``python native_graph.py --self-test`` for the isolated arithmetic audit;
``pilot_native_graph.py`` runs saved scientific graphs with Rich.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from fractions import Fraction
import argparse
import ctypes as ct
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import time

import numpy as np


HERE = Path(__file__).resolve().parent
FLAGS = ("-std=c11", "-O3", "-shared", "-fno-fast-math",
         "-ffp-contract=off", "-fno-unsafe-math-optimizations",
         "-fno-associative-math", "-fexcess-precision=standard",
         "-march=x86-64", "-mtune=generic")
_LIBRARY_CACHE = {}


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _timer():
    return time.perf_counter(), time.process_time()


def _elapsed(start):
    return {"wall_seconds": time.perf_counter()-start[0],
            "cpu_seconds": time.process_time()-start[1]}


def _phase(reporter, description, total):
    return reporter.task(description, total=total or None, unit="nodes") if reporter else nullcontext(None)


def _build_library():
    """Build once per exact source/compiler/flags tuple; never use fast-math."""
    compiler = shutil.which(os.environ.get("CC", "gcc"))
    if compiler is None:
        raise RuntimeError("Install GCC on PATH or set CC to the GCC executable.")
    source = HERE / "native_graph.c"
    provenance = {
        "c_source_sha256": _hash_file(source),
        "python_source_sha256": _hash_file(__file__),
        "compiler": Path(compiler).name,
        "compiler_sha256": _hash_file(compiler),
        "compiler_flags": list(FLAGS),
        "compiler_version": subprocess.run([compiler, "--version"],
                         check=True, capture_output=True, text=True).stdout.splitlines()[0],
        "arithmetic": "IEEE binary64; ordered reductions; no reassociation or floating-point contraction",
        "threads": 1,
    }
    identity = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    if identity in _LIBRARY_CACHE:
        return _LIBRARY_CACHE[identity]
    build_dir = HERE / "native-build" / identity[:24]
    build_dir.mkdir(parents=True, exist_ok=True)
    library_path = build_dir / "native_graph.dll"
    if not library_path.exists():
        completed = subprocess.run([compiler, *FLAGS, str(source), "-o", str(library_path)],
                                   check=True, capture_output=True, text=True)
        (build_dir / "compiler_output.txt").write_text(completed.stdout+completed.stderr)
    provenance["dll_path"] = library_path.relative_to(HERE).as_posix()
    provenance["dll_sha256"] = _hash_file(library_path)
    (build_dir / "build.json").write_text(json.dumps(provenance, indent=2)+"\n")
    library = ct.CDLL(str(library_path))
    library.ng_create.argtypes = [ct.c_uint64, ct.c_uint64] + [ct.c_void_p]*9
    library.ng_create.restype = ct.c_void_p
    library.ng_step.argtypes = [ct.c_void_p, ct.c_uint64]
    library.ng_step.restype = ct.c_int
    library.ng_outputs.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint64, ct.c_void_p]
    library.ng_outputs.restype = ct.c_int
    library.ng_statistics.argtypes = [ct.c_void_p, ct.c_void_p]
    library.ng_statistics.restype = None
    library.ng_destroy.argtypes = [ct.c_void_p]
    library.ng_destroy.restype = None
    library.ng_binary64_contract.argtypes = []
    library.ng_binary64_contract.restype = ct.c_uint32
    if library.ng_binary64_contract() != 64:
        raise RuntimeError("Compiler did not provide IEEE binary64 double")
    _LIBRARY_CACHE[identity] = library, provenance
    return library, provenance


@dataclass
class NativePlan:
    """Contiguous immutable graph arrays; keep one instance for repeated runs."""
    graph: object
    kinds: np.ndarray
    offsets: np.ndarray
    children: np.ndarray
    radial_ids: np.ndarray
    coefficient_real: np.ndarray
    coefficient_imag: np.ndarray
    coefficient_abs: np.ndarray
    references: np.ndarray
    roots: np.ndarray
    radial_symbols: tuple
    sha256: str
    timings: dict

    @property
    def arrays(self):
        return (self.kinds, self.offsets, self.children, self.radial_ids,
                self.coefficient_real, self.coefficient_imag, self.coefficient_abs,
                self.references, self.roots)


def prepare_graph(graph, reporter=None):
    """Flatten topological nodes without reordering terms or factoring them.

    Exact rationals are converted exactly as in ``dag_engine.evaluate_dag``.
    Reference counts are independently reconstructed, including repeated roots
    and repeated children, before permitting native memory reuse.
    """
    started = _timer()
    if np.finfo(np.longdouble).eps != np.finfo(np.float64).eps:
        raise RuntimeError("Native binary64 does not match this platform's reference longdouble")
    count = len(graph.nodes)
    if not count or not graph.outputs:
        raise ValueError("A nonempty graph and output roots are required")
    kinds = np.empty(count, dtype=np.uint8)
    offsets = np.empty(count+1, dtype=np.uint64)
    offsets[0] = 0
    kinds_by_name = {"zero": 0, "one": 1, "radial": 2, "linear": 3, "product": 4}
    symbols = []
    radial_ids = np.zeros(count, dtype=np.uint64)
    with _phase(reporter, "Inspect native graph layout", count) as task:
        for index, node in enumerate(graph.nodes):
            kind = node[0]
            kinds[index] = kinds_by_name[kind]
            edges = len(node[1]) if kind == "linear" else 2 if kind == "product" else 0
            offsets[index+1] = offsets[index]+edges
            if kind == "radial":
                radial_ids[index] = len(symbols)
                symbols.append(node[1])
            if task and ((index+1) % 65536 == 0 or index+1 == count):
                task.advance((index % 65536)+1)
    edge_count = int(offsets[-1])
    children = np.empty(edge_count, dtype=np.uint64)
    cr = np.zeros(edge_count, dtype=np.float64)
    ci = np.zeros(edge_count, dtype=np.float64)
    ca = np.zeros(edge_count, dtype=np.float64)
    references = np.zeros(count, dtype=np.uint64)
    roots = np.asarray(graph.outputs, dtype=np.uint64)
    if np.any(roots >= count):
        raise ValueError("Invalid graph output index")
    for root in roots:
        references[root] += 1
    coefficient_cache = {}
    with _phase(reporter, "Prepare ordered native graph edges", count) as task:
        for index, node in enumerate(graph.nodes):
            start = int(offsets[index])
            if node[0] == "linear":
                for offset, (child, pair) in enumerate(node[1]):
                    if not 0 <= child < index:
                        raise ValueError("Graph is not topologically ordered")
                    edge = start+offset
                    children[edge] = child
                    references[child] += 1
                    converted = coefficient_cache.get(pair)
                    if converted is None:
                        z = np.clongdouble(float(pair[0]))+1j*np.clongdouble(float(pair[1]))
                        converted = float(z.real), float(z.imag), float(abs(z))
                        coefficient_cache[pair] = converted
                    cr[edge], ci[edge], ca[edge] = converted
            elif node[0] == "product":
                for offset, child in enumerate(node[1:]):
                    if not 0 <= child < index:
                        raise ValueError("Graph is not topologically ordered")
                    children[start+offset] = child
                    references[child] += 1
            if task and ((index+1) % 65536 == 0 or index+1 == count):
                task.advance((index % 65536)+1)
    if not np.array_equal(references, np.asarray(graph.references, dtype=np.uint64)):
        raise ValueError("Frozen graph reference counts do not match its actual edges and roots")
    arrays = (kinds, offsets, children, radial_ids, cr, ci, ca, references, roots)
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(memoryview(array).cast("B"))
        array.flags.writeable = False
    digest.update(repr(tuple(symbols)).encode())
    return NativePlan(graph, *arrays, tuple(symbols), digest.hexdigest(), _elapsed(started))


def evaluate_dag_native(graph, evaluator, reporter=None, prepared=None):
    """Return all inverse-width coefficients and operation-wise error indicators.

    Progress is emitted only between bounded native chunks and completed radial
    leaves. Keyboard cancellation frees all native buffers in a ``finally``.
    The radial evaluator and its quadrature/cache policy are supplied by callers.
    """
    started = _timer()
    if graph.metadata["insertions"] > len(evaluator.positions):
        raise ValueError("One separated position per insertion is required")
    plan = prepare_graph(graph, reporter) if prepared is None else prepared
    if plan.graph is not graph:
        raise ValueError("Prepared plan belongs to another graph object")
    count = len(evaluator.alphas)
    if count < 1:
        raise ValueError("At least one alpha is required")
    library, provenance = _build_library()
    radial_started = _timer()
    radial_data = np.empty((len(plan.radial_symbols), 4, count), dtype=np.float64)
    epsilon = np.finfo(np.float64).eps
    with _phase(reporter, "Evaluate unchanged radial leaves", len(plan.radial_symbols)) as task:
        for index, symbol in enumerate(plan.radial_symbols):
            value = evaluator.radial(symbol)
            absolute = evaluator.radial_absolute[symbol]
            factor = (4*evaluator.maximum_reduction_terms+16)*epsilon
            gamma = factor/(1-factor) if factor < 1 else np.inf
            radial_data[index, 0] = value.real
            radial_data[index, 1] = value.imag
            radial_data[index, 2] = absolute
            radial_data[index, 3] = absolute*gamma
            if task and ((index+1) % 128 == 0 or index+1 == len(plan.radial_symbols)):
                task.advance((index % 128)+1)
    radial_timing = _elapsed(radial_started)
    array_args = (plan.kinds, plan.offsets, plan.children, plan.radial_ids,
                  plan.coefficient_real, plan.coefficient_imag, plan.coefficient_abs,
                  radial_data, plan.references)
    context = library.ng_create(len(graph.nodes), count, *(a.ctypes.data for a in array_args))
    if not context:
        raise MemoryError("Native graph context allocation failed")
    arithmetic_started = _timer()
    output = np.empty((len(plan.roots), 4, count), dtype=np.float64)
    statistics = np.empty(4, dtype=np.uint64)
    try:
        with _phase(reporter, "Execute ordered native graph", len(graph.nodes)) as task:
            for start in range(0, len(graph.nodes), 65536):
                stop = min(start+65536, len(graph.nodes))
                status = library.ng_step(context, stop)
                if status:
                    raise RuntimeError(f"Native graph execution failed with status {status}")
                if task:
                    task.advance(stop-start)
        status = library.ng_outputs(context, plan.roots.ctypes.data, len(plan.roots), output.ctypes.data)
        if status:
            raise RuntimeError(f"Native graph output extraction failed with status {status}")
        library.ng_statistics(context, statistics.ctypes.data)
    finally:
        library.ng_destroy(context)
    arithmetic_timing = _elapsed(arithmetic_started)
    coefficients = np.empty((len(plan.roots), count), dtype=np.complex128)
    coefficients.real = output[:, 0]
    coefficients.imag = output[:, 1]
    elapsed = _elapsed(started)
    diagnostics = {
        "absolute_term_sum": output[:, 2].copy(),
        "roundoff_indicator": output[:, 3].copy(),
        "roundoff_scope": "DAG operation-wise propagated arithmetic bound; independent radial order refinement required; special-function error excluded",
        "accumulation_dtype": "float64", "accumulation_epsilon": float(epsilon),
        "extra_precision_over_float64": False,
        "numeric_peak_live_bytes": int(statistics[0]), "numeric_cache_bytes": int(statistics[0]),
        "numeric_memory_scope": "Peak live graph arrays; excludes graph plan, radial cache, radial staging and quadrature work arrays",
        "native_pool_bytes": int(statistics[1]),
        "native_plan_bytes": sum(a.nbytes for a in plan.arrays),
        "native_radial_staging_bytes": radial_data.nbytes,
        "retained_radial_cache_bytes": sum(value.nbytes for cache in
                            (evaluator.radials, evaluator.radial_absolute) for value in cache.values()),
        "radial_integrals": len(evaluator.radials), "graph_nodes": len(graph.nodes),
        "exact_zero_degrees": graph.metadata["exact_zero_degrees"],
        "quadrature_order": evaluator.order, "seconds": elapsed["wall_seconds"],
        "cpu_seconds": elapsed["cpu_seconds"], "radial_timing": radial_timing,
        "arithmetic_timing": arithmetic_timing, "prepare_timing": plan.timings,
        "native_plan_sha256": plan.sha256, "native_provenance": provenance,
    }
    return coefficients, diagnostics


def self_test(reporter=None):
    """Independent finite complex edge cases, repeated roots and buffer reuse."""
    from dag_engine import ArithmeticGraph, evaluate_dag
    nodes = [("zero",), ("one",), ("radial", "a"), ("radial", "b"),
             ("product", 2, 3), ("product", 2, 2),
             ("linear", ((4, (Fraction(1, 3), Fraction(-2, 7))),
                          (5, (Fraction(-3, 2), Fraction(1, 5))),
                          (1, (Fraction(2), Fraction(0))))),
             ("linear", ((6, (Fraction(1), Fraction(0))),
                          (6, (Fraction(-1), Fraction(0))))),
             ("product", 4, 7)]
    roots = (0, 1, 4, 5, 6, 7, 8, 6)
    references = [0]*len(nodes)
    for node in nodes:
        for child in ([entry[0] for entry in node[1]] if node[0] == "linear"
                      else node[1:] if node[0] == "product" else []):
            references[child] += 1
    for root in roots:
        references[root] += 1
    graph = ArithmeticGraph(tuple(nodes), roots, tuple(references),
                            {"insertions": 1, "exact_zero_degrees": [0]})

    class Leaves:
        def __init__(self):
            self.positions = (0j,)
            self.alphas = np.arange(7)
            self.order = 1
            self.maximum_reduction_terms = 0
            self.radials = {}
            self.radial_absolute = {}

        def radial(self, name):
            self.maximum_reduction_terms += 7
            value = np.array(([1+2j, -3+.125j, 0j, 1e-100+1e-100j,
                               1e100-1e100j, -0.+0j, .1+.3j] if name == "a"
                              else [2-3j, .75-4j, 1j, 1e100+1e100j,
                                    1e-100-1e-100j, 1j, -.2+.7j]), dtype=np.complex128)
            self.radials[name] = value
            self.radial_absolute[name] = abs(value)
            return value

    expected, old = evaluate_dag(graph, Leaves())
    actual, new = evaluate_dag_native(graph, Leaves(), reporter=reporter)
    equality = {"coefficients_bitwise_equal": bool(np.array_equal(actual, expected)),
                "absolute_sums_bitwise_equal": bool(np.array_equal(new["absolute_term_sum"], old["absolute_term_sum"])),
                "roundoff_bitwise_equal": bool(np.array_equal(new["roundoff_indicator"], old["roundoff_indicator"])),
                "peak_live_bytes_equal": new["numeric_peak_live_bytes"] == old["numeric_peak_live_bytes"]}
    # NumPy may dispatch complex products to fused SIMD instructions. The C
    # contract deliberately uses unfused operations, so coefficient bit patterns
    # can differ while all absolute sums and arithmetic bounds remain identical.
    difference = abs(actual-expected)
    combined = new["roundoff_indicator"]+old["roundoff_indicator"]
    equality["within_combined_arithmetic_bounds"] = bool(np.all(difference <= combined))
    assert all(value for key, value in equality.items() if key != "coefficients_bitwise_equal"), equality
    # Explicit scalar multiplication checks independent of the graph reference.
    left, right = Leaves().radial("a"), Leaves().radial("b")
    explicit = np.array([complex(x.real*y.real-x.imag*y.imag,
                                 x.real*y.imag+x.imag*y.real) for x, y in zip(left, right)])
    assert np.array_equal(actual[2], explicit)
    assert np.array_equal(actual[5], np.zeros(7))
    return {**equality, "max_scaled_coefficient_difference": float(np.max(difference/np.maximum(1, abs(expected)))),
            "difference_note": "Native complex multiplication is explicitly unfused. NumPy CPU dispatch may fuse arithmetic; this distinction is covered by operation-wise bounds, not hidden as bitwise parity.",
            "explicit_complex_product": True,
            "cancellation_zero": True, "duplicate_output": True,
            "native_provenance": new["native_provenance"],
            "timings": {k: new[k] for k in ("radial_timing", "arithmetic_timing", "prepare_timing")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True)
    parser.add_argument("--output", type=Path, default=HERE/"results/native_graph_self_test_v1.json")
    args = parser.parse_args()
    from wzw_progress import ProgressRun
    with ProgressRun(name="Native graph arithmetic verification") as reporter:
        result = self_test(reporter)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
