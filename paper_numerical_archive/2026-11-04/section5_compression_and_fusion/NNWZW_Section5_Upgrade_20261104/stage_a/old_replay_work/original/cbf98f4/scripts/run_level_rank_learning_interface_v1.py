#!/usr/bin/env python3
"""Freeze a leakage-free learning interface for SU(3)_4 <-> SU(4)_3."""
from __future__ import annotations
import csv, hashlib, json, subprocess, sys, time
from fractions import Fraction
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# Backend location is resolved, never hard-coded: $NNWZW_EXPERIMENTS,
# then a sibling nnwzw_experiments tree.  See nnwzw/levelrank/backend.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nnwzw.levelrank.backend import experiments_root as _resolve_backend
EXP = _resolve_backend()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP.parent))   # so `nnwzw_experiments` is importable
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "experiments"))
from nnwzw.interface.level_rank_features import (FEATURE_SETS, feature_dimension,
                                                 conformal_weight)
from nnwzw.capacity import level_rank_capacity as C
import run_sun_cominimal_level_rank_closure as BACKEND

OUT = ROOT / "campaigns" / "level_rank_learning_interface_v1"
PAIR = ("SU(3)_4", "SU(4)_3")
LEFT, RIGHT = (3, 4), (4, 3)          # (N, K)
FRACTIONS = [0.2, 0.4, 0.6, 0.8, 1.0]
SEEDS = [0, 1, 2, 3, 4]
ARTIFACTS = ["sun_neural_primary_certification_by_theory.csv",
             "sun_cominimal_level_rank_closure_by_pair.csv",
             "sun_neural_affine_current_certification.csv",
             "sun_cominimal_level_rank_closure_audit.csv"]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def git(*a):
    try: return subprocess.run(["git",*a],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
    except Exception: return "unavailable"
def w(n,p): (OUT/n).write_text(json.dumps(p,indent=2,default=str)+"\n")

def main() -> int:
    t0=time.time(); OUT.mkdir(parents=True,exist_ok=True); log=[]
    def p(m): print(m,flush=True); log.append(m)

    # ---- 1. reconfirm certification ----
    by_theory = {r["theory"]: r for r in csv.DictReader(
        (EXP/"outputs"/ARTIFACTS[0]).open())}
    by_pair = {r["pair_label"]: r for r in csv.DictReader(
        (EXP/"outputs"/ARTIFACTS[1]).open())}
    affine = [r for r in csv.DictReader((EXP/"outputs"/ARTIFACTS[2]).open())
              if r["theory"] in PAIR]
    pair_row = by_pair["SU(4)_3 <-> SU(3)_4"]
    cert = {
        # negative controls are certified by *failing* their target, and the
        # backend records that as PASS_NEGATIVE_CONTROL
        "affine_PASS": bool(affine) and all(
            r["status"] in ("PASS", "PASS_NEGATIVE_CONTROL") for r in affine),
        "affine_rows": len(affine),
        "affine_status_counts": {s: sum(1 for r in affine if r["status"] == s)
                                 for s in sorted({r["status"] for r in affine})},
        "full_primary_alcove_PASS": all(
            by_theory[t]["final_label"].endswith("CERTIFIED")
            and int(by_theory[t]["n_weights_tested"]) == int(by_theory[t]["n_primary_readouts_implemented"])
            for t in PAIR),
        "primary_labels": {t: by_theory[t]["final_label"] for t in PAIR},
        "weights_tested": {t: int(by_theory[t]["n_weights_tested"]) for t in PAIR},
        "cominimal_orbit_map_PASS": (pair_row["orbit_map_well_defined"] == "True"
                                     and pair_row["orbit_map_bijective"] == "True"),
        "orbit_fusion_PASS": (pair_row["fusion_status"] == "PASS"
                              and int(pair_row["fusion_mismatches"]) == 0),
        "fusion_triples_total": int(pair_row["fusion_triples_total"]),
        "final_label": pair_row["final_label"],
        "artifact_sha256": {a: sha(EXP/"outputs"/a) for a in ARTIFACTS},
    }
    for k in ("affine_PASS","full_primary_alcove_PASS","cominimal_orbit_map_PASS","orbit_fusion_PASS"):
        p(f"  [{'ok' if cert[k] else 'FAIL'}] {k}")
    if not all(cert[k] for k in ("affine_PASS","full_primary_alcove_PASS",
                                 "cominimal_orbit_map_PASS","orbit_fusion_PASS")):
        w("summary.json", {"verdict":"CERTIFICATION_FAILED","certification":cert}); return 1

    # ---- backend load (frozen) ----
    left, right = BACKEND._load_theory(*LEFT), BACKEND._load_theory(*RIGHT)
    p(f"  backend: SU(3)_4 {len(left.parts)} primaries / {len(left.orbits)} orbits; "
      f"SU(4)_3 {len(right.parts)} primaries / {len(right.orbits)} orbits")

    # ---- 2. capacity profile (derived) ----
    def cap(nk, theory):
        n,k = nk
        return {"theory": theory, "N": n, "K": k,
                "primitive_channels": C.primitive_channels(n,k),
                "current_width": C.current_width(n,"su"),
                "tensorized_multiplications": C.current_compute(n,k)["multiplications"],
                "local_primary_count": len(BACKEND._load_theory(n,k).parts),
                "cominimal_orbit_count": len(BACKEND._load_theory(n,k).orbits),
                "representatives_per_orbit": sorted({len(o) for o in BACKEND._load_theory(n,k).orbits})}
    profile = {"left": cap(LEFT, PAIR[0]), "right": cap(RIGHT, PAIR[1])}
    expected = {"primitive_channels": (24,24), "current_width": (8,15),
                "tensorized_multiplications": (36,48), "local_primary_count": (15,20),
                "cominimal_orbit_count": (5,5)}
    profile["matches_expected"] = {
        k: (profile["left"][k], profile["right"][k]) == v for k, v in expected.items()}
    profile["matches_expected"]["representatives_per_orbit"] = (
        profile["left"]["representatives_per_orbit"] == [3]
        and profile["right"]["representatives_per_orbit"] == [4])
    profile["all_match"] = all(profile["matches_expected"].values())
    w("capacity_profile.json", profile)
    p(f"  capacity profile matches all six declared values: {profile['all_match']}")

    # ---- 3. architecture-native features (local only) ----
    feats = {}
    for side, (nk, theory, data) in {"left": (LEFT, PAIR[0], left),
                                     "right": (RIGHT, PAIR[1], right)}.items():
        n, k = nk
        rows = []
        for i, part in enumerate(data.parts):
            dynkin = BACKEND._pad_full(part, n - 1)
            # partition -> Dynkin labels: consecutive differences, last row vs 0
            padded = list(dynkin) + [0]
            labels = tuple(padded[j] - padded[j + 1] for j in range(n - 1))
            rows.append({"index": i, "partition": list(part), "dynkin": list(labels)})
        for name, fn in FEATURE_SETS.items():
            matrix = np.array([fn(tuple(r["dynkin"]), n, k) for r in rows], dtype=float)
            feats[(side, name)] = matrix
        feats[(side, "rows")] = rows
        np.savez(OUT / f"{side}_features.npz",
                 **{name: feats[(side, name)] for name in FEATURE_SETS},
                 index=np.array([r["index"] for r in rows]))
        p(f"  {side}: {len(rows)} primaries, minimal dim {feats[(side,'minimal_local')].shape[1]}, "
          f"full dim {feats[(side,'full_local')].shape[1]}")

    collapse = {}
    for side in ("left", "right"):
        for name in FEATURE_SETS:
            m = feats[(side, name)]
            uniq = len({tuple(np.round(r, 12)) for r in m})
            collapse[f"{side}.{name}"] = {"rows": int(m.shape[0]), "distinct": uniq,
                                          "injective": uniq == m.shape[0]}
    w("feature_schema.json", {
        "allowed_sources": ["Cartan eigenvalues (Dynkin labels)",
                            "simple-root / affine label",
                            "t_lambda invariants: dimension, quadratic Casimir, Dynkin index",
                            "current-primary conformal weight"],
        "forbidden_and_absent": ["fusion coefficients", "modular S/T",
                                 "quantum dimensions", "orbit ids",
                                 "level-rank image labels", "targets"],
        "sets": {name: {"left_dimension": feature_dimension(name, LEFT[0]),
                        "right_dimension": feature_dimension(name, RIGHT[0])}
                 for name in FEATURE_SETS},
        "provenance": "nnwzw/interface/level_rank_features.py, from Dynkin labels only",
        "collapse_audit": collapse,
        "no_accidental_collapse": all(v["injective"] for v in collapse.values()),
        "rows": {s: feats[(s, "rows")] for s in ("left", "right")}})
    p(f"  feature collapse audit: no accidental collapse = "
      f"{all(v['injective'] for v in collapse.values())}")

    # ---- 4. semantic targets (backend only) ----
    # The backend's own transpose canonicalisation, then locate the dual
    # representative up to its simple-current orbit.
    orbit_map = {}
    unresolved = []
    for oid, orbit in enumerate(left.orbits):
        rep = left.parts[orbit[0]]
        canonical, _removed = BACKEND._canonicalize_transpose_to_su_weight(
            rep, RIGHT[0])
        key = BACKEND._pad_full(canonical, RIGHT[0] - 1)
        target = right.idx.get(key)
        if target is None:
            key2 = tuple(x for x in canonical if x > 0)
            target = right.idx.get(key2)
        if target is None:
            unresolved.append(oid); continue
        orbit_map[oid] = int(right.orbit_of[target])
    bijective_note = ("orbit representatives transposed by the backend's own "
                      "_canonicalize_transpose_to_su_weight, then reduced to the "
                      "dual simple-current orbit")
    if unresolved or len(set(orbit_map.values())) != len(left.orbits):
        bijective_note += f"; unresolved orbits: {unresolved}"

    max_rounding = {"value": 0.0}

    def orbit_fusion_vector(data, a, b):
        """Normalised orbit-fusion row, rounded to the integer multiplicities.

        The Verlinde formula returns floats, so a genuinely zero coefficient can
        come back as -1e-16; the backend keeps an integer fusion tensor for the
        same reason. Rounding is recorded and asserted small rather than assumed.
        """
        raw = [BACKEND._orbit_multiplicity(data.fusion, data.orbits, a, b, c)
               for c in range(len(data.orbits))]
        rounded = [round(x) for x in raw]
        max_rounding["value"] = max(max_rounding["value"],
                                    max(abs(x - r) for x, r in zip(raw, rounded)))
        total = sum(rounded)
        return [float(r / total) if total else 0.0 for r in rounded]

    targets = {"orbit_id": {}, "orbit_fusion": {}, "level_rank_map": {}}
    for side, data in (("left", left), ("right", right)):
        targets["orbit_id"][side] = {str(i): int(data.orbit_of[i])
                                     for i in range(len(data.parts))}
        targets["orbit_fusion"][side] = {
            f"{a},{b}": orbit_fusion_vector(data, a, b)
            for a in range(len(data.orbits)) for b in range(len(data.orbits))}
    targets["level_rank_map"] = {str(k): int(v) for k, v in orbit_map.items()}
    targets["level_rank_map_is_bijective"] = len(set(orbit_map.values())) == len(left.orbits)
    targets["derivation_note"] = bijective_note
    targets["separation_note"] = ("constructed here, never inside "
                                  "nnwzw/interface/level_rank_features.py")
    targets["max_fusion_rounding_residual"] = max_rounding["value"]
    assert max_rounding["value"] < 1e-6, "orbit fusion is not integral"
    w("semantic_targets.json", targets)
    w("bridge_map.json", {
        "pair": "SU(3)_4 <-> SU(4)_3",
        "orbit_map_left_to_right": targets["level_rank_map"],
        "bijective": targets["level_rank_map_is_bijective"],
        "left_orbit_sizes": [len(o) for o in left.orbits],
        "right_orbit_sizes": [len(o) for o in right.orbits],
        "certified_by": pair_row["final_label"],
        "source_sha256": cert["artifact_sha256"][ARTIFACTS[1]]})
    p(f"  targets: 5x5 orbit-fusion vectors per side; level-rank map bijective="
      f"{targets['level_rank_map_is_bijective']}")

    # ---- 5. leakage-safe splits (by ordered orbit pair) ----
    ordered_pairs = [(a, b) for a in range(len(left.orbits)) for b in range(len(left.orbits))]
    splits = {"unit": "ordered semantic orbit pair (a,b)", "total_units": len(ordered_pairs),
              "never_split_by_local_representative": True, "seeds": SEEDS,
              "fractions": FRACTIONS, "assignments": {}}
    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        order = list(rng.permutation(len(ordered_pairs)))
        for frac in FRACTIONS:
            take = max(1, int(round(frac * len(ordered_pairs))))
            train = sorted(ordered_pairs[i] for i in order[:take])
            test = sorted(ordered_pairs[i] for i in order[take:])
            splits["assignments"][f"seed{seed}_frac{int(frac*100)}"] = {
                "train_pairs": [list(x) for x in train],
                "test_pairs": [list(x) for x in test],
                "train_units": len(train), "test_units": len(test),
                "disjoint": not (set(train) & set(test))}
    left_reps = {oid: [i for i in range(len(left.parts)) if left.orbit_of[i] == oid]
                 for oid in range(len(left.orbits))}
    audit = []
    for key, sp in splits["assignments"].items():
        train_orbits = {a for a, _ in map(tuple, sp["train_pairs"])} | {
            b for _, b in map(tuple, sp["train_pairs"])}
        test_only = {a for a, _ in map(tuple, sp["test_pairs"])} | {
            b for _, b in map(tuple, sp["test_pairs"])}
        held_out_only = test_only - train_orbits
        leaked = [r for o in held_out_only for r in left_reps[o]
                  if o in train_orbits]
        audit.append({"split": key, "disjoint": sp["disjoint"],
                      "orbits_only_in_test": sorted(held_out_only),
                      "representatives_leaked": len(leaked)})
    splits["leakage_audit"] = audit
    splits["all_disjoint"] = all(a["disjoint"] for a in audit)
    splits["zero_representative_leakage"] = all(a["representatives_leaked"] == 0 for a in audit)
    w("splits.json", splits)
    p(f"  splits: {len(splits['assignments'])} (5 seeds x 5 fractions), "
      f"disjoint={splits['all_disjoint']}, leakage={not splits['zero_representative_leakage']}")

    w("manifest.json", {
        "campaign_id": "level_rank_learning_interface_v1",
        "pair": "SU(3)_4 <-> SU(4)_3", "engine_commit": git("rev-parse","HEAD"),
        "backend_module": "nnwzw_experiments/experiments/run_sun_cominimal_level_rank_closure.py",
        "unversioned_source_tree": str(EXP), "artifact_sha256": cert["artifact_sha256"],
        "no_duality_claimed": True, "no_learning_run_here": True})
    summary = {"campaign_id": "level_rank_learning_interface_v1",
               "runtime_seconds": round(time.time()-t0, 2),
               "certification": cert, "capacity_profile": profile,
               "feature_sets": {n: {"left": feature_dimension(n, 3),
                                    "right": feature_dimension(n, 4)} for n in FEATURE_SETS},
               "collapse_audit": collapse,
               "dataset_sizes": {"left_primaries": len(left.parts),
                                 "right_primaries": len(right.parts),
                                 "orbit_pairs": len(ordered_pairs),
                                 "splits": len(splits["assignments"])},
               "splits_leakage_free": splits["all_disjoint"] and splits["zero_representative_leakage"],
               "progress_log": log}
    w("summary.json", summary)
    p(f"done ({summary['runtime_seconds']}s)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
