#!/usr/bin/env python3
"""Run the reproducible NNFT architecture-duality discovery campaign."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from architecture_duality_discovery_v3 import (
    SU_BACKEND_AVAILABLE,
    SU_BACKEND_IMPORT_ERROR,
    RingRecord,
    build_backend_registry,
    collision_cascade,
    negative_controls,
    registry_payload,
    run_blind_calibration,
)
from coherent_nality_groupoid import (
    audit_coherent_groupoid,
    edges_from_certificates,
)
from nnft_architecture_parameter_scan import run_parameter_scan


SEED = 20260727


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _load_registry(path: Path) -> tuple[list[RingRecord], list[dict[str, Any]]]:
    payload = json.loads(path.read_text())
    return (
        [RingRecord.from_dict(x) for x in payload["records"]],
        list(payload.get("rejected_derived_or_backend_layers", [])),
    )


def _report(
    *,
    summary: dict[str, Any],
    blind: dict[str, Any],
    certified: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    nnft: dict[str, Any],
    nality: dict[str, Any],
    rejected: list[dict[str, Any]],
) -> str:
    known = [x for x in certified if x.get("known_equivalence_explanation")]
    unexplained = [
        x
        for x in certified
        if not x.get("known_equivalence_explanation")
    ]
    falsified = [x for x in candidates if x.get("decision") == "rejected"]
    lines = [
        "# Real NNFT architecture-duality discovery campaign",
        "",
        "## Outcome",
        "",
        f"The default finite campaign registered **{summary['n_registry_records']}** "
        f"audited architecture layers, attempted explicit maps for "
        f"**{summary['n_explicit_map_attempts']}** fingerprint survivors, and certified "
        f"**{summary['n_certified_maps']}** finite maps.",
        "",
        f"Unexplained certified candidates: **{len(unexplained)}**. "
        "No relation is called a new duality automatically.",
        "",
        "## Recovered known calibrations",
        "",
    ]
    for row in blind["calibrations"]:
        cert = row["certificate"]
        lines.append(
            f"- `{row['source']}` → `{row['target']}`: "
            f"`{cert['status']}`, {cert['complete_triples_checked']} complete triples, "
            f"maximum residual {cert['maximum_tensor_residual']}; metadata hidden and "
            "no known map supplied."
        )
    lines += ["", "## Implementation-gauge equivalences", ""]
    if nnft["implementation_gauge_classes"]:
        lines.append(
            f"- {len(nnft['implementation_gauge_classes'])} primitive-kernel classes "
            "collapse regulator, presentation, and global-sign branches."
        )
    else:
        lines.append("- None.")
    lines += ["", "## Explained presentation equivalences", ""]
    if known:
        for row in known:
            lines.append(
                f"- `{row['source']}` ↔ `{row['target']}` — "
                f"`{row['known_equivalence_explanation']}`; grade "
                f"`{row['grade']}`."
            )
    else:
        lines.append("- None.")
    lines += ["", "## Unexplained candidates", ""]
    if unexplained:
        for row in unexplained:
            lines.append(
                f"- `{row['source']}` ↔ `{row['target']}` — `{row['grade']}`; "
                "see `certified_maps.json` for the permutation certificate."
            )
    else:
        lines.append(
            "- None survived the known-equivalence audit with a complete certified map."
        )
    lines += ["", "## Fully falsified collisions", ""]
    by_stage = Counter(x["rejection_stage"] for x in falsified)
    for stage, count in sorted(by_stage.items()):
        lines.append(f"- `{stage}`: {count} rejected architecture pairs.")
    lines += ["", "## Coherent n-alities", ""]
    if nality["components"]:
        for component in nality["components"]:
            lines.append(
                f"- {', '.join(f'`{x}`' for x in component['nodes'])}: "
                f"strict={component['strict_coherence']}, "
                f"automorphism-twisted={component['automorphism_twisted_coherence']}, "
                f"grade `{component['grade']}`."
            )
    else:
        lines.append("- No connected certified component of size at least three.")
    lines += ["", "## Rejected derived layers", ""]
    lines.append(
        f"- {len(rejected)} attempted backends/quotients were not admitted. Each reason "
        "is retained in `registry.json`; no nonintegral or nonassociative projection "
        "was promoted as a theory."
    )
    lines += [
        "",
        "## Exact claim boundaries",
        "",
        "- Every exact result is a finite audit certificate for the listed rank, level, "
        "layer, tensor, and convention. Nothing here is a uniform theorem.",
        "- A fingerprint, central charge, level, label count, quantum-dimension multiset, "
        "or spectral hash alone is never promoted.",
        "- The supplied odd-B orthonormal orbit layer is retained as its calibrated "
        "nonintegral/nonunital orbit-fusion algebra; it is not relabeled as an integral "
        "based fusion ring.",
        "- Resolved B/D packet results concern the certified packet tensor and typed "
        "highest-weight primary bridge. They do not certify full lowering-current "
        "matrices or all weight-space components.",
        "- Relative-twist agreement promotes only the finite records for which twist "
        "data are present. Missing twist data never imply modular equivalence.",
        "- NNFT deformations without a recognized target and explicit complete tensor "
        "map remain local chiral-algebra conjectures.",
        "- Cached neural files are used only as local/primary evidence. No Monte Carlo "
        "cache is used to infer fusion or modular certification.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "python run_real_discovery_campaign.py",
        "pytest -q test_explicit_fusion_map_solver.py "
        "test_architecture_duality_discovery_v3.py "
        "test_nnft_architecture_parameter_scan.py",
        "```",
        "",
        f"Deterministic seed: `{summary['deterministic_seed']}`. "
        f"Runtime: `{summary['runtime_seconds']:.3f}` seconds.",
    ]
    return "\n".join(lines) + "\n"


def run_campaign(
    output_dir: Path,
    *,
    deep: bool = False,
    resume: bool = False,
    include_su: bool = True,
) -> dict[str, Any]:
    started = time.monotonic()
    if include_su and not SU_BACKEND_AVAILABLE:
        raise RuntimeError(
            "SU cominimal backend requested but unavailable: "
            f"{SU_BACKEND_IMPORT_ERROR}. Install/bundle nnwzw_experiments, "
            "or rerun with --no-su."
        )
    random.seed(SEED)
    np.random.seed(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)
    registry_path = output_dir / "registry.json"
    registry_journal = output_dir / "registry_records.jsonl"
    candidate_path = output_dir / "candidates.jsonl"
    if resume and registry_path.is_file():
        records, rejected = _load_registry(registry_path)
    else:
        registry_journal.write_text("")
        candidate_path.write_text("")
        records, rejected = build_backend_registry(
            deep=deep,
            label_cap=70 if deep else 40,
            product_dimension_cap=25 if deep else 12,
            include_su=include_su,
            journal_path=registry_journal,
        )
        _write_json(
            registry_path, registry_payload(records, rejected, deep=deep)
        )
    if not candidate_path.exists():
        candidate_path.write_text("")
    blind = run_blind_calibration(records)
    if not blind["all_passed"]:
        raise RuntimeError("blind calibration failed; campaign stopped")
    _write_json(output_dir / "blind_calibration.json", blind)
    candidates, certified = collision_cascade(
        records,
        candidate_journal=candidate_path,
        max_maps=512 if deep else 256,
        resume=resume,
    )
    _write_json(output_dir / "certified_maps.json", certified)

    tensors = {r.record_id: r.fusion_tensor for r in records}
    vacua = {r.record_id: r.vacuum_index for r in records}
    nality = audit_coherent_groupoid(
        tensors, edges_from_certificates(certified), vacuum_indices=vacua
    )
    _write_json(output_dir / "nality_components.json", nality)

    nnft_path = output_dir / "nnft_parameter_scan.json"
    if resume and nnft_path.is_file():
        nnft = json.loads(nnft_path.read_text())
    else:
        nnft = run_parameter_scan(
            deep=deep,
            target_record_ids=[r.record_id for r in records],
            jsonl_path=candidate_path,
        )
        _write_json(nnft_path, nnft)
    map_controls = negative_controls(records, certified)
    controls = {
        "fusion_map_shuffle_controls": map_controls,
        "nnft_one_ingredient_controls": nnft[
            "one_ingredient_perturbation_controls"
        ],
        "negative_control_failures": [
            x for x in map_controls if not x["passed"]
        ]
        + nnft["negative_control_failures"],
    }
    _write_json(output_dir / "negative_controls.json", controls)
    if controls["negative_control_failures"]:
        raise RuntimeError("negative control failure; campaign stopped")

    grade_counts = Counter(x.get("grade", "UNCLASSIFIED") for x in certified)
    grade_counts.update(
        x.get("grade", "UNCLASSIFIED")
        for x in nnft["local_signature_collisions"]
    )
    unexplained = [
        x
        for x in certified
        if not x.get("known_equivalence_explanation")
    ]
    summary = {
        "campaign": "real_nnft_architecture_duality_discovery_v3",
        "mode": "deep" if deep else "default",
        "deterministic_seed": SEED,
        "n_registry_records": len(records),
        "n_rejected_layers": len(rejected),
        "n_pair_records": len(candidates),
        "n_explicit_map_attempts": sum(
            x.get("decision") == "explicit_map_attempted" for x in candidates
        ),
        "n_certified_maps": len(certified),
        "n_unexplained_certified_candidates": len(unexplained),
        "n_nality_components": len(nality["components"]),
        "blind_calibration_passed": blind["all_passed"],
        "negative_controls_passed": True,
        "grade_counts": dict(sorted(grade_counts.items())),
        "su_backend_included": include_su,
        "runtime_seconds": time.monotonic() - started,
        "claim_boundary": (
            "Finite machine-audited certificates only; no uniform theorem and no "
            "automatic new-duality claim."
        ),
    }
    _write_json(output_dir / "summary.json", summary)
    report = _report(
        summary=summary,
        blind=blind,
        certified=certified,
        candidates=candidates,
        nnft=nnft,
        nality=nality,
        rejected=rejected,
    )
    Path("REAL_DISCOVERY_CAMPAIGN_REPORT.md").write_text(report)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("discovery_results_v3")
    )
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-su", action="store_true")
    args = parser.parse_args()
    summary = run_campaign(
        args.output_dir,
        deep=args.deep,
        resume=args.resume,
        include_su=not args.no_su,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
