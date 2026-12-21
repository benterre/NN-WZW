"""Rebuild the orbit-averaged labels in Eq. (5.6) for the two Table 3 tasks."""
import argparse
from collections import Counter
from fractions import Fraction
from importlib.util import find_spec
from itertools import product
import json
import os
from pathlib import Path
import sys

import numpy as np


def orbit_values(theory, groups):
    integers = theory.fusion
    error = float(np.max(abs(theory.fusion_raw - integers)))
    if error >= 1e-6:
        raise ArithmeticError(f"Non-integral Verlinde coefficients for {theory.name}: {error:g}")
    tensor = {}
    for a, b, c in product(range(len(groups)), repeat=3):
        numerator = int(integers[np.ix_(groups[a], groups[b], groups[c])].sum())
        fraction = Fraction(numerator, len(groups[a]) * len(groups[b]))
        if fraction.denominator != 1:
            raise ArithmeticError(f"Non-integral orbit multiplicity for {theory.name}: {fraction}")
        tensor[a, b, c] = fraction.numerator
    return tensor, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    if find_spec("cupy") is not None:
        parser.error("Use the CPU-only project environment to import the legacy algebra utilities.")
    legacy = Path(__file__).resolve().parents[1] / "Misc/legacy-wakimoto-and-duality"
    sys.path.insert(0, str(legacy))
    # The historical module creates local output directories at import.
    current = Path.cwd()
    try:
        os.chdir(output.parent)
        from level_rank import AffineWZWData, SimpleLieAlgebra, level_rank_orbit_map, su_orbits
    finally:
        os.chdir(current)

    records = []
    for n, k, expected in [(5, 2, {0: 13, 1: 14}), (4, 3, {0: 72, 1: 52, 2: 1})]:
        source = AffineWZWData(SimpleLieAlgebra("A", n-1), k)
        target = AffineWZWData(SimpleLieAlgebra("A", k-1), n)
        source_groups, target_groups = su_orbits(source), su_orbits(target)
        a, a_error = orbit_values(source, source_groups)
        b, b_error = orbit_values(target, target_groups)
        mapping = level_rank_orbit_map(source, target)
        if set(mapping.values()) != set(range(len(target_groups))):
            raise ArithmeticError(f"Orbit correspondence is not bijective for SU({n})_{k}")
        if Counter(b.values()) != expected:
            raise ArithmeticError(f"Unexpected label counts for SU({k})_{n}")
        if any(value != b[tuple(mapping[index] for index in key)] for key, value in a.items()):
            raise ArithmeticError(f"Transposed orbit labels disagree for SU({n})_{k}")
        records.append({
            "source": [n, k],
            "target": [k, n],
            "orbit_correspondence": mapping,
            "target_multiplicities": dict(sorted(Counter(b.values()).items())),
            "integrality_error": max(a_error, b_error),
            "target_labels": [{"orbits": list(key), "multiplicity": value} for key, value in b.items()],
        })

    with output.open("x", encoding="utf-8") as stream:
        json.dump(records, stream, indent=2)
        stream.write("\n")
    for row in records:
        print(f"SU({row['source'][0]})_{row['source'][1]}: {row['target_multiplicities']}")


if __name__ == "__main__":
    main()
