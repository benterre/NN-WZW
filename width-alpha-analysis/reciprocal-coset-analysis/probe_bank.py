"""Fixed physical probes for the two different same-theory comparisons.

The basis map is algebraic and shared within each pair.  W23 and W32 are
separately dimensioned metrics: no identity map between three and eight currents
is asserted.  Saved engineering scales remove units, not fitted amplitudes.
"""
from dataclasses import dataclass, asdict
from fractions import Fraction as F
from itertools import combinations
import math

from models import current


# Two predeclared observation geometries and a separate fresh validation bank.
# Historical calibration positions are retained for a transparent regression
# comparison; validation coordinates are not used to tune alpha.
POSITIONS = (
    (1.30 + .10j, .80 + .20j, .30 + .05j, -.10 + .10j),
    (1.55 + .30j, .91 - .10j, .42 + .12j, -.13 - .07j),
)
VALIDATION_POSITIONS = (
    (1.21 - .17j, .69 + .24j, .11 - .13j, -.34 + .19j),
    (1.73 + .22j, .85 + .04j, .39 - .21j, -.27 - .08j),
)


@dataclass(frozen=True)
class Probe:
    name: str
    sector: str
    operators: tuple[str, ...]
    connected: bool = False


def bank(n):
    probes = [Probe(f"J{a}J{a}", "JJ", (f"J{a}", f"J{a}")) for a in range(1, n*n)]
    # Include mixed Cartan and off-diagonal two-point controls, not just diagonals.
    probes += [Probe("J1J2", "JJ", ("J1", "J2"))]
    probes += [Probe("J1J2J3", "JJJ", ("J1", "J2", "J3"))]
    fourth = [("J1", "J2", "J1", "J2"), ("J1", "J1", "J3", "J3")]
    if n == 3:
        probes += [Probe("J3J8", "JJ", ("J3", "J8"))]
        probes += [Probe("J1J4J7", "JJJ", ("J1", "J4", "J7")),
                   Probe("J4J5J8", "JJJ", ("J4", "J5", "J8")),
                   Probe("J6J7J8", "JJJ", ("J6", "J7", "J8")),
                   Probe("three_root_cycle", "JJJ", ("E12", "E23", "E31"))]
        fourth += [("J1", "J4", "J1", "J4"), ("J4", "J5", "J6", "J7"),
                   ("J3", "J3", "J8", "J8")]
    for pattern in fourth:
        label = "".join(pattern)
        probes += [Probe(label, "JJJJ", pattern), Probe("connected_" + label, "connected_JJJJ", pattern, True)]
    probes += [Probe("TJ" + str(a), "TJ", ("T", "J" + str(a))) for a in range(1, n*n)]
    probes += [Probe("TT", "TT", ("T", "T")), Probe("TTT", "TTT", ("T", "T", "T")),
               Probe("TJ1J1", "TJJ", ("T", "J1", "J1")),
               Probe("TJ3J3", "TJJ", ("T", "J3", "J3"))]
    if n == 3:
        probes += [Probe("TJ8J8", "TJJ", ("T", "J8", "J8")), Probe("TJ4J4", "TJJ", ("T", "J4", "J4"))]
    return tuple(probes)


def resolve_operator(model, label):
    """Return the actual polynomial and its fixed generator normalization."""
    if label == "T":
        return model["stress"], 1.
    if label.startswith("J"):
        index = int(label[1:]) - 1
        return model["currents"][index], model["current_scales"][index]
    if label.startswith("E") and len(label) == 3:
        i, j = int(label[1]) - 1, int(label[2]) - 1
        n = model["n"]
        spec = {(n - 1 - i, n - 1 - j): (F(1), F(0))}
        return current(model["matrix"], spec), 1 / math.sqrt(2)
    raise ValueError(label)


def physical_scale(pattern, z):
    """Fixed homogeneous scale; matches the inherited bank where applicable."""
    if len(pattern) == 1:
        return 1.
    if len(pattern) == 2:
        return (z[0] - z[1]) ** sum(2 if field == "T" else 1 for field in pattern)
    if len(pattern) == 3:
        if pattern == ("T", "T", "T"):
            return ((z[0] - z[1]) * (z[1] - z[2]) * (z[2] - z[0]))**2
        if pattern[0] == "T":
            return (z[0] - z[1])**2 * (z[0] - z[2])**2
        return (z[0] - z[1]) * (z[1] - z[2]) * (z[2] - z[0])
    return (z[0] - z[1])**2 * (z[2] - z[3])**2


def set_partitions(indices):
    """All set partitions, for connected moments with their FINITE lower means."""
    indices = tuple(indices)
    if not indices:
        yield ()
        return
    first, rest = indices[0], indices[1:]
    for partition in set_partitions(rest):
        yield ((first,),) + partition
        for i, block in enumerate(partition):
            yield partition[:i] + ((first,) + block,) + partition[i+1:]


def required_moments(probes):
    """Named operator pattern plus position slots, including connected submoments."""
    requests = set()
    for probe in probes:
        slots = tuple(range(len(probe.operators)))
        requests.add((probe.operators, slots))
        if probe.connected:
            for size in range(1, len(slots)):
                for selected in combinations(slots, size):
                    requests.add((tuple(probe.operators[i] for i in selected), selected))
    return sorted(requests, key=lambda value: (len(value[0]), value))


def metadata(n):
    probes = bank(n)
    return {"n": n, "probes": [asdict(probe) for probe in probes],
            "complex_probes_per_geometry": len(probes), "observation_geometries": len(POSITIONS),
            "metric": f"W{n}{5-n}=I/(2 * number_of_complex_probes) in saved engineering-scaled coordinates",
            "individual_metric": "magnitude of scaled complex error divided by sqrt(2)",
            "sector_metric": "root mean square of individual realified complex errors",
            "aggregate_metric": "root mean square over the fixed complete implemented probe bank",
            "coverage": "full diagonal JJ and TJ; selected mixed higher-current and stress components, not complete higher tensors"}
