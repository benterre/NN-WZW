"""Evaluated width/alpha grids and honest finite-resolution optimum summaries.

No interpolation creates a numerical result here.  In particular, expansion of
an alpha interval means evaluating a new 301-node coefficient table.  The
optimization is a separate operation for each width and each observable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


def width_grid(count: int = 301, maximum: int = 2**18) -> np.ndarray:
    """Return distinct integer widths, including every power of two and both ends.

    Rounding a logarithmic grid creates duplicate small widths.  Insert unused
    integers at the midpoints of the largest remaining log gaps until there
    are exactly ``count`` evaluated widths; never duplicate or interpolate a
    data column.  Counts smaller than the mandatory power-of-two set fail.
    """
    required = {1, maximum} | {2**j for j in range(maximum.bit_length()) if 2**j <= maximum}
    if maximum < 1 or not len(required) <= count <= maximum:
        raise ValueError("Grid count must fit the distinct positive integers and mandatory powers.")
    values = required | set(np.rint(np.geomspace(1, maximum, count - len(required))).astype(int))
    while len(values) < count:
        ordered = np.array(sorted(values), dtype=np.int64)
        gaps = np.log(ordered[1:] / ordered[:-1])
        gaps[np.diff(ordered) <= 1] = -1
        i = int(np.argmax(gaps))
        candidate = int(round(np.sqrt(float(ordered[i]) * ordered[i + 1])))
        candidate = max(int(ordered[i]) + 1, min(candidate, int(ordered[i + 1]) - 1))
        values.add(candidate)
    result = np.array(sorted(values), dtype=np.int64)
    assert len(result) == count and len(set(result)) == count
    assert set(required).issubset(result)
    return result


def alpha_grid(lower: float = -2.0, upper: float = 2.0, count: int = 301) -> np.ndarray:
    """An ordered alpha grid that includes zero exactly, even after expansion."""
    if not lower < 0 < upper or count < 3:
        raise ValueError("Alpha bounds must straddle zero and count must be at least three.")
    left = max(1, min(count - 2, int(round((count - 1) * -lower / (upper - lower)))))
    result = np.r_[np.linspace(lower, 0, left + 1), np.linspace(0, upper, count - left)[1:]]
    assert len(result) == count and len(np.unique(result)) == count and 0 in result
    return result


def cell_edges(centres: np.ndarray) -> np.ndarray:
    """Midpoint cell edges in the coordinates actually shown on the axes."""
    centres = np.asarray(centres, dtype=float)
    if centres.ndim != 1 or centres.size < 2 or np.any(np.diff(centres) <= 0):
        raise ValueError("Cell centres must be strictly increasing.")
    midpoint = (centres[:-1] + centres[1:]) / 2
    return np.r_[centres[0] - (midpoint[0] - centres[0]), midpoint,
                 centres[-1] + centres[-1] - midpoint[-1]]


def evaluate_coefficients(coefficients: np.ndarray, widths: np.ndarray, *, subtract_gaussian=False):
    """Evaluate every power of 1/m using Horner, with degree-first coefficients.

    ``coefficients[j, a, ...]`` is c_j at alpha node a.  The Gaussian term is
    c_0, independent of alpha for the compensated feature law.  Tail dimensions
    hold physical components/positions.  The output is alpha by width by ... .
    """
    coefficients = np.asarray(coefficients)
    invwidth = 1.0 / np.asarray(widths, dtype=float)
    tail = (1,) * (coefficients.ndim - 2)
    invwidth = invwidth.reshape((1, len(widths)) + tail)
    result = np.zeros((coefficients.shape[1], len(widths)) + coefficients.shape[2:], dtype=complex)
    stop = 1 if subtract_gaussian else 0
    for degree in range(coefficients.shape[0] - 1, stop - 1, -1):
        result = result * invwidth + coefficients[degree, :, None, ...]
    return result * invwidth if subtract_gaussian else result


@dataclass
class Optimum:
    alpha_star: np.ndarray
    minimum: np.ndarray
    near_mask: np.ndarray
    lower_edge_widths: np.ndarray
    upper_edge_widths: np.ndarray
    resolved_widths: np.ndarray


def optimum(alpha, error, floor=0.0, *, fraction=0.05, edge_margin=2) -> Optimum:
    """Each column's minimum and 5% band plus the local integration floor.

    Invalid cells remain missing.  A column unresolved at the integration floor
    has no defensible unique optimum: return NaN, and expose its near-mask.  It
    is not evidence for a minimum at either end of the alpha interval.
    """
    alpha = np.asarray(alpha, dtype=float)
    error = np.asarray(error, dtype=float)
    floor = np.broadcast_to(np.asarray(floor, dtype=float), error.shape)
    if error.ndim != 2 or error.shape[0] != len(alpha):
        raise ValueError("Expected error[alpha,width].")
    valid = np.isfinite(error) & (error >= 0) & np.isfinite(floor) & (floor >= 0)
    safe = np.where(valid, error, np.inf)
    index = np.argmin(safe, axis=0)
    minimum = safe[index, np.arange(error.shape[1])]
    min_floor = floor[index, np.arange(error.shape[1])]
    near = valid & (error <= (1 + fraction) * minimum[None, :] + floor + min_floor[None, :])
    # Flat/noise-limited objectives are distinguished from a boundary optimum.
    spread = np.max(np.where(valid, error, -np.inf), axis=0) - minimum
    resolved = np.isfinite(minimum) & (spread > 2 * np.max(np.where(valid, floor, 0), axis=0))
    resolved &= spread > np.finfo(float).eps * np.maximum(1, minimum)
    star = np.where(resolved, alpha[index], np.nan)
    margin = max(1, edge_margin)
    return Optimum(star, minimum, near,
                   resolved & np.any(near[:margin], axis=0),
                   resolved & np.any(near[-margin:], axis=0), resolved)


def bracket_alpha(
    evaluate: Callable[[np.ndarray], list[tuple[np.ndarray, np.ndarray]]],
    *, lower=-2.0, upper=2.0, pilot_nodes=61, max_expansions=8,
):
    """Expand a common direct/coset interval until every resolved band is interior.

    ``evaluate`` returns (error, numerical_floor) pairs for all requested maps,
    normally TT's direct and coset E_FW/E_CFT and paired discrepancy.  A history
    is returned for provenance.  Failure to bracket is explicit, never hidden
    by clipping an optimal curve.  Final 301-node evaluation is the caller's job.
    """
    history = []
    for attempt in range(max_expansions + 1):
        nodes = alpha_grid(lower, upper, pilot_nodes)
        results = [optimum(nodes, error, floor) for error, floor in evaluate(nodes)]
        low = any(np.any(item.lower_edge_widths) for item in results)
        high = any(np.any(item.upper_edge_widths) for item in results)
        history.append({"lower": lower, "upper": upper, "nodes": len(nodes),
                        "lower_boundary_active": bool(low), "upper_boundary_active": bool(high)})
        if not low and not high:
            return lower, upper, history
        span = upper - lower
        lower -= span / 2 if low else 0
        upper += span / 2 if high else 0
    raise RuntimeError(f"Alpha minima remain unbracketed after evaluated expansion: {history}")
