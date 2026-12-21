"""Batch independent alpha columns through the unchanged native evaluator.

The radial integrals, graph, ordered sums and per-column arithmetic are
unchanged. Only the number of simultaneous native vectors is limited. The
bound below covers native arithmetic buffers, not the graph or radial cache.
"""
from __future__ import annotations

import time
import numpy as np
from native_graph import evaluate_dag_native, prepare_graph


class RadialColumns:
    """A zero-copy view of already computed radial leaves at selected alphas."""
    def __init__(self, original, selection):
        self.original, self.selection = original, selection
        self.alphas = original.alphas[selection]
        self.positions, self.order = original.positions, original.order
        self.radials, self.radial_absolute = {}, {}

    @property
    def maximum_reduction_terms(self):
        return self.original.maximum_reduction_terms

    def radial(self, symbol):
        value = self.original.radial(symbol)[self.selection]
        self.radials[symbol] = value
        self.radial_absolute[symbol] = self.original.radial_absolute[symbol][self.selection]
        return value


def evaluate_batched(graph, evaluator, reporter=None, prepared=None,
                     max_buffer_bytes=2*1024**3):
    """Return the same coefficients/indicators with bounded alpha-vector width.

    A graph with n nodes cannot retain more than n native buffers. Each buffer
    has four binary64 vectors. This conservative upper bound avoids an extra
    traversal of a potentially very large graph. Small graphs use the existing
    evaluator directly. Large graphs reuse one prepared plan and one radial
    cache across every batch; no radial integral is sampled again.
    """
    if max_buffer_bytes < 1:
        raise ValueError("The native-buffer budget must be positive")
    count = len(evaluator.alphas)
    bound_per_alpha = 4*8*len(graph.nodes)
    batch_size = min(count, max(1, int(max_buffer_bytes)//max(1, bound_per_alpha)))
    if count == 0:
        raise ValueError("At least one alpha is required")
    if batch_size >= count:
        return evaluate_dag_native(graph, evaluator, reporter, prepared)
    started = time.perf_counter()
    plan = prepare_graph(graph, reporter) if prepared is None else prepared
    # The production worker prefetches these in its established Bessel-cache
    # order. This fallback also supports a caller with a fresh radial bank.
    for symbol in plan.radial_symbols:
        if symbol not in evaluator.radials:
            evaluator.radial(symbol)
    initial_radials = len(evaluator.radials)
    values, records = [], []
    for start in range(0, count, batch_size):
        columns = RadialColumns(evaluator, slice(start, min(start+batch_size, count)))
        value, record = evaluate_dag_native(graph, columns, reporter, plan)
        values.append(value); records.append(record)
    if len(evaluator.radials) != initial_radials:
        raise AssertionError("Alpha batching unexpectedly created new radial leaves")
    combined = dict(records[0])
    for key in ("absolute_term_sum", "roundoff_indicator"):
        combined[key] = np.concatenate([record[key] for record in records], axis=1)
    for key in ("numeric_peak_live_bytes", "numeric_cache_bytes", "native_pool_bytes",
                "native_radial_staging_bytes"):
        combined[key] = max(record[key] for record in records)
    for key in ("radial_timing", "arithmetic_timing"):
        combined[key] = {name:sum(record[key][name] for record in records)
                         for name in records[0][key]}
    combined.update(seconds=time.perf_counter()-started,
        cpu_seconds=sum(record["cpu_seconds"] for record in records),
        retained_radial_cache_bytes=sum(value.nbytes for cache in
            (evaluator.radials, evaluator.radial_absolute) for value in cache.values()),
        radial_integrals=initial_radials, alpha_batch_size=batch_size,
        alpha_batch_count=len(records), native_buffer_budget_bytes=int(max_buffer_bytes),
        conservative_native_buffer_bound_bytes=batch_size*bound_per_alpha,
        minimum_single_alpha_bound_exceeds_budget=bound_per_alpha > max_buffer_bytes,
        alpha_batching_scope="Independent columns; same native operations and cached radial leaves")
    return np.concatenate(values, axis=1), combined
