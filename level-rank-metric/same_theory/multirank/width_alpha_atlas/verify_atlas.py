"""Independent source and saved-array checks for the width/alpha atlas.

CPU only. This command never substitutes a new readout or sampling estimator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ALGEBRA = HERE.parent / "algebra"
sys.path.insert(0, str(ALGEBRA))
from atlas import (F, Law, POSITIONS, cartan_moment, cartan_vectors,
                   multiply, recipe_add, recipe_scale, remap)
from direct_wzw_progress import progress_run


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def component_definitions(n):
    """Recover labels independently of the plotting code, in source order."""
    h = cartan_vectors(n)
    patterns = [("HH", (i, i), False) for i in range(len(h))]
    patterns += [
        ("HHH", (0, min(1, len(h)-1), len(h)-1), False),
        ("HHHH", (0, 0, len(h)-1, len(h)-1), False),
        ("connected_HHHH", (0, 0, len(h)-1, len(h)-1), True),
    ]
    if len(h) > 1:
        patterns.append(("mixed_HH", (0, len(h)-1), False))
    result = {}
    for ix, (kind, indices, connected) in enumerate(patterns):
        key = f"{kind}_{ix}"
        factors = [2*sum(x*x for x in h[i]) for i in indices]
        result[key] = {
            "generators": [f"H{i}" for i in indices],
            "diagonal_generators": [[str(v) for v in h[i]] for i in indices],
            "normalization_squared": str(np.prod(factors)),
            "connected": connected,
        }
    for key, generators, norm2 in [
        ("EF", ["E0_1", "E1_0"], 4),
        ("HEF", ["H0", "E0_1", "E1_0"], 4),
        ("EFEF", ["E0_1", "E1_0", "E0_1", "E1_0"], 16),
        ("root_cycle", ["E0_1", "E1_2", "E2_0"], 8),
        ("TT", ["T", "T"], 1),
        ("TH", ["T", "H0"], 1),
        ("TEF", ["T", "E0_1", "E1_0"], 4),
    ]:
        if key == "root_cycle" and n == 2:
            continue
        result[key] = {"generators": generators,
                       "normalization_squared": str(norm2), "connected": False}
    return result


def validate_grid(alpha, width):
    alpha = np.asarray(alpha)
    width = np.asarray(width)
    assert alpha.shape == (301,) and np.unique(alpha).size == 301
    assert np.all(np.diff(alpha) > 0) and np.isfinite(alpha).all()
    assert alpha[0] == -2 and alpha[-1] == 2 and np.any(alpha == 0)
    assert width.shape == (301,) and np.unique(width).size == 301
    assert np.issubdtype(width.dtype, np.integer)
    assert width[0] == 1 and width[-1] >= 2**18
    assert np.all(np.diff(width) > 0)
    assert set(2**np.arange(19)).issubset(set(width.tolist()))


def stable_delta(coeff, width):
    """Evaluate complex inverse-width powers with independent long-double sums."""
    coeff = np.asarray(coeff, dtype=np.clongdouble)
    inv = np.longdouble(1)/np.asarray(width, dtype=np.longdouble)
    out = np.zeros(coeff.shape[:-1]+inv.shape, dtype=np.clongdouble)
    for j in range(1, coeff.shape[-1]):
        out += coeff[..., j, None]*inv**j
    return out


def source_checks(run):
    folder = ALGEBRA / "results"
    registry = json.loads((folder / "registry.json").read_text(encoding="utf-8"))
    with (folder / "recipes.pkl").open("rb") as stream:
        recipes = pickle.load(stream)
    saved = np.load(folder / "coefficients.npz")
    baseline_path = HERE.parents[1] / "alpha_finite_width/results/exact_readout/radial_recipes.pkl"
    with baseline_path.open("rb") as stream:
        baseline = pickle.load(stream)
    rows = []
    with run.task("Exact sector and component definitions", total=len(registry), unit="pairs") as task:
        for row in registry:
            n, k = row["N"], row["k"]
            label = f"N{n}_k{k}"
            bank = recipes[label]
            definitions = component_definitions(n)
            pair = {"pair": label, "N": n, "k": k, "representations": {}}
            for rep in ("A", "B"):
                keys = list(bank[rep])
                assert keys == list(row["scopes"][rep]["sectors"])
                assert saved[label+"_"+rep].shape == (2, len(keys), 61, 5)
                h = cartan_vectors(n)
                rank, level = (n, k) if rep == "A" else (n*k, 1)
                hrep = h if rep == "A" else [tuple(v for v in x for _ in range(k)) for x in h]
                indices = (0, 0, len(h)-1, len(h)-1)
                fourth = next(key for key in keys if key.startswith("HHHH_"))
                connected = next(key for key in keys if key.startswith("connected_HHHH_"))
                subtractions = []
                for a, b, c, d in [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)]:
                    left = remap(cartan_moment(rank, level, hrep, (indices[a], indices[b])), (a, b))
                    right = remap(cartan_moment(rank, level, hrep, (indices[c], indices[d])), (c, d))
                    subtractions.append(recipe_scale(multiply(left, right), F(-1)))
                assert recipe_add(bank[rep][fourth], *subtractions) == bank[rep][connected]
                components = []
                for key in keys:
                    assert key in definitions
                    degrees = sorted(set(j for j, _ in bank[rep][key]))
                    if key.startswith("HHH_"):
                        assert not bank[rep][key]
                    components.append({"key": key, **definitions[key], "degrees": degrees,
                                       "exact_zero_bias": not any(j > 0 for j in degrees)})
                pair["representations"][rep] = components
            for key in bank["A"]:
                if key.startswith("HH_") or key.startswith("mixed_HH_"):
                    direct = {q: v for q, v in bank["A"][key].items() if q[0] == 1}
                    parent = {q: v for q, v in bank["B"][key].items() if q[0] == 1}
                    assert recipe_scale(direct, F(k*k)) == parent
            if k == 1:
                assert bank["A"] == bank["B"]
                assert np.array_equal(saved[label+"_A"], saved[label+"_B"])
            if (n, k) == (2, 3):
                for rep in ("A", "B"):
                    fourth = next(key for key in bank[rep] if key.startswith("HHHH_"))
                    assert bank[rep]["HH_0"] == baseline[rep][(2, 2)]
                    assert bank[rep][fourth] == baseline[rep][(2, 2, 2, 2)]
                    assert bank[rep]["TT"] == baseline[rep][("T", "T")]
                    assert bank[rep]["TH"] == recipe_scale(baseline[rep][("T", 2)], F(-1))
                pair["baseline_overlap"] = "HH, HHHH, TT identical; TH differs only by sign. Banks and aggregate metrics differ."
            rows.append(pair)
            task.advance()
    return {"pairs": rows, "source_hashes": {str(p.relative_to(HERE.parents[2])): sha256(p) for p in
            [folder/"registry.json", folder/"recipes.pkl", folder/"coefficients.npz", baseline_path]}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--coefficients", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    with progress_run("Independent width/alpha atlas verification", "Exact sources, definitions, grids, saved pixels, and gallery artifacts") as run:
        connected = run.wait_connected(timeout=10)
        result = source_checks(run)
        if args.coefficients:
            from verify_arrays import coefficient_checks, map_checks
            result["coefficients"] = coefficient_checks(args.coefficients, run)
            if args.data:
                result["maps"] = map_checks(args.data, args.coefficients, run)
    result.update(relay_connected=connected, relay_flush_ok=run.flush_ok)
    (output/"checks.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"pairs": len(result["pairs"]), "relay_connected": connected,
                      "relay_flush_ok": run.flush_ok}))


if __name__ == "__main__":
    main()
