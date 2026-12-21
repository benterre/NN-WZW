"""Fixed current/stress probes and algebraic bases for all 16 target pairs."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import json
import math
import pickle

from build_rank_circuits import generators
from probe_bank import Probe, bank as primary_bank, required_moments

HERE = Path(__file__).resolve().parent
READOUTS = HERE / "full_rank_circuits_v2"


@lru_cache(maxsize=2)
def bundle(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def model(identity, directory=READOUTS):
    directory = Path(directory)
    registry = json.loads((directory/"manifest.json").read_text())
    record = registry["models"][identity]
    data = bundle(str(directory/record["file"]))
    return data["circuit"], data["roots"]["models"][identity]


def operator(engine, readout, label):
    if label == "T":
        return readout["stress"], 1.+0j
    if label.startswith("J"):
        record = readout["currents"][int(label[1:])-1]
        if record["real"] and record["imaginary"]:
            raise ValueError("Standard generator unexpectedly has two complex coefficient parts")
        return ((record["real"], complex(record["scale"])) if record["real"] else
                (record["imaginary"], 1j*record["scale"]))
    if label.startswith("E") and len(label) == 3:
        i, j = int(label[1])-1, int(label[2])-1
        n = readout["n"]
        if i == j or not (0 <= i < n and 0 <= j < n):
            raise ValueError(label)
        return readout["matrix"][n-1-j][n-1-i], 1/math.sqrt(2)
    raise ValueError(label)


def reference_metadata(n, k):
    basis, scales = generators(n)
    return {"n": n, "k": k, "generators": basis, "generator_scales": scales}


def bank(n):
    """Preserve original n=2/3 banks; extend directions without fitting data."""
    answer = list(primary_bank(n))
    names = {probe.name for probe in answer}
    def add(probe):
        if probe.name not in names:
            answer.append(probe); names.add(probe.name)
    if n >= 4:
        diagonal = [r*r-1 for r in range(2, n+1)]
        for a, b in combinations(diagonal, 2):
            add(Probe(f"J{a}J{b}", "JJ", (f"J{a}", f"J{b}")))
        add(Probe("three_root_cycle", "JJJ", ("E12", "E23", "E31")))
        for r in range(3, n+1):
            first, diagonal_current = (r-1)**2, r*r-1
            pattern = (f"J{first}", f"J{first+1}", f"J{diagonal_current}")
            add(Probe("".join(pattern), "JJJ", pattern))
            cycle = (f"E1{r-1}", f"E{r-1}{r}", f"E{r}1")
            add(Probe(f"root_cycle_1{r-1}{r}", "JJJ", cycle))
            for j in (first, diagonal_current):
                add(Probe(f"TJ{j}J{j}", "TJJ", ("T", f"J{j}", f"J{j}")))
            pattern = ("J1", f"J{first}", "J1", f"J{first}")
            label = "".join(pattern)
            add(Probe(label, "JJJJ", pattern))
            add(Probe("connected_"+label, "connected_JJJJ", pattern, True))
        pattern = ("J3", "J3", f"J{diagonal[-1]}", f"J{diagonal[-1]}")
        label = "".join(pattern)
        add(Probe(label, "JJJJ", pattern))
        add(Probe("connected_"+label, "connected_JJJJ", pattern, True))
    return tuple(answer)


def requests(n):
    """Includes every finite lower mean needed by connected fourth currents."""
    return required_moments(bank(n))
