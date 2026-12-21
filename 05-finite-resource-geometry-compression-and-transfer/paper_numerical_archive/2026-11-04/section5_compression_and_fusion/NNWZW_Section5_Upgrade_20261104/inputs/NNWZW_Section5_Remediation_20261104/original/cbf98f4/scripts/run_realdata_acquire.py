#!/usr/bin/env python3
"""Gate D0/D1: acquisition provenance, inventory and canonical table.

Re-runnable ingestion for the real-experimental-data WZW benchmark.  It does
not re-download (raw files are pinned by SHA-256 and excluded from Git); it
verifies what is on disk, inventories every file and column, builds the tidy
canonical table, and cross-checks the published panels against one another.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from nnwzw.realdata import iftikhar2018 as I  # noqa: E402

RAW = ROOT / "external_data" / "raw"
STAGE = ROOT / "external_data" / "staging"
OUT = ROOT / "campaigns" / "wzw_realdata_benchmark_v1"
DERIVED = ROOT / "external_data" / "derived"

SOURCES = [
    dict(dataset_id="iftikhar2018",
         citation="Z. Iftikhar et al., Science 360, 1315-1320 (2018)",
         doi="10.1126/science.aan5592",
         asset="Data File S1 (supplementary)",
         url="https://www.science.org/doi/suppl/10.1126/science.aan5592/"
             "suppl_file/aan5592_iftikhar_data-file-s1.zip",
         path="iftikhar2018/aan5592_iftikhar_data-file-s1.zip",
         licence="AAAS supplementary material; article marked FULL ACCESS. "
                 "Raw file not redistributed in this repository.",
         retrieval="fetched in-session through the article page; the publisher "
                   "CDN rejects plain HTTP clients with 403"),
    dict(dataset_id="pouse2023",
         citation="W. Pouse et al., Nature Physics 19, 492 (2023)",
         doi="10.25740/mx151nn9365",
         asset="Stanford Digital Repository deposit",
         url="https://stacks.stanford.edu/file/druid:mx151nn9365/"
             "twoSiteChargeKondoData.zip",
         path="pouse2023/twoSiteChargeKondoData.zip",
         licence="CC BY-SA 4.0 (per SDR cocina metadata); world-downloadable",
         retrieval="direct download from stacks.stanford.edu"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_manifest(access_date: str):
    out = []
    for s in SOURCES:
        p = RAW / s["path"]
        rec = dict(s)
        rec["access_date"] = access_date
        if p.exists():
            rec.update(present=True, bytes=p.stat().st_size, sha256=sha256(p))
        else:
            rec.update(present=False, bytes=None, sha256=None)
        out.append(rec)
    return out


def inventory_iftikhar():
    root = STAGE / "iftikhar2018"
    files = []
    for f in sorted(root.glob("*")):
        rec = dict(dataset_id="iftikhar2018", filename=f.name,
                   bytes=f.stat().st_size, sha256=sha256(f))
        if f.suffix == ".dat":
            rows = list(csv.reader(f.open(), delimiter="\t"))
            names, units = rows[0], rows[1]
            third = rows[2] if len(rows) > 2 else []
            try:
                float(third[0]); notes, body = [], rows[2:]
            except (ValueError, IndexError):
                notes, body = third, rows[3:]
            body = [r for r in body if r and any(c.strip() for c in r)]
            missing = sum(1 for r in body for c in r
                          if c.strip() in ("", "--", "nan", "NaN"))
            fig = f.stem.replace("DataFig", "")
            rec.update(kind="tsv_table", n_columns=len(names), n_data_rows=len(body),
                       shape=[len(body), len(names)],
                       column_names=names, units=units, qualifiers=notes,
                       missing_values=missing,
                       figure_panel=fig,
                       description=I.PANELS.get(fig, (None, "not consumed"))[1])
        else:
            rec.update(kind="text", description="archive readme")
        files.append(rec)
    return files


def inventory_pouse():
    root = STAGE / "pouse2023"
    files = []
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(root).as_posix()
        rec = dict(dataset_id="pouse2023", filename=rel, bytes=f.stat().st_size)
        suf = f.suffix.lower()
        # readme: .txt are measurements, .dat are NRG calculations
        rec["content_class"] = ("measurement" if suf == ".txt" else
                                "nrg_calculation" if suf == ".dat" else
                                "notebook" if suf == ".ipynb" else
                                "figure_pdf" if suf == ".pdf" else "other")
        if suf in (".txt", ".dat") and f.stat().st_size < 8_000_000:
            try:
                lines = f.read_text(errors="replace").splitlines()
                body = [l for l in lines if l.strip()]
                first = body[0] if body else ""
                delim = "\t" if "\t" in first else ("," if "," in first else None)
                ncol = len(first.split(delim)) if delim else len(first.split())
                rec.update(n_lines=len(body), inferred_columns=ncol,
                           delimiter={"\t": "tab", ",": "comma"}.get(delim, "whitespace"),
                           header_preview=first[:200])
            except Exception as exc:  # noqa: BLE001
                rec["parse_error"] = str(exc)
        files.append(rec)
    return files


def cross_checks(rows):
    def idx(panel):
        return {(round(r["tau1"], 4), round(r["T_K"], 6)): r["G"]
                for r in rows if r["panel"] == panel}

    def cmp(a, b, label):
        common = set(a) & set(b)
        diffs = [abs(a[k] - b[k]) for k in common]
        return dict(comparison=label, shared_points=len(common),
                    exact_matches=sum(1 for d in diffs if d == 0.0),
                    max_abs_diff=(max(diffs) if diffs else None),
                    verdict="EXACT" if diffs and max(diffs) == 0.0 else "MISMATCH")

    checks = [cmp(idx("2A"), idx("4A"), "Fig2A vs Fig4A (2CK G_13)"),
              cmp(idx("2B"), idx("4B"), "Fig2B vs Fig4B (3CK G_123)")]

    a2 = idx("2A")
    ts = sorted({t for (_t, t) in [(k, k[1]) for k in a2]})
    g6 = {(round(r["tau1"], 4), r["T_K"]): r["G"]
          for r in rows if r["panel"] == "6" and r["tau2"] == 0.0}
    matched = exact = 0
    mx = 0.0
    for (tau, t6), v in g6.items():
        cand = [t for t in ts if abs(t - t6) / t6 < 0.02]
        if not cand:
            continue
        t2 = min(cand, key=lambda t: abs(t - t6))
        if (tau, t2) in a2:
            d = abs(a2[(tau, t2)] - v)
            matched += 1
            exact += d == 0.0
            mx = max(mx, d)
    checks.append(dict(comparison="Fig6(tau_2=0) vs Fig2A, T matched to 2%",
                       shared_points=matched, exact_matches=exact,
                       max_abs_diff=mx,
                       verdict="EXACT" if matched and mx == 0.0 else "MISMATCH",
                       note="confirms tau_2 == 0 is the two-channel limit"))
    return checks


def main() -> int:
    access_date = date.today().isoformat()
    OUT.mkdir(parents=True, exist_ok=True)
    DERIVED.mkdir(parents=True, exist_ok=True)
    manifest = hash_manifest(access_date)
    missing = [m["dataset_id"] for m in manifest if not m["present"]]

    inv = inventory_iftikhar() + inventory_pouse()
    rows = I.load_all(STAGE / "iftikhar2018")
    checks = cross_checks(rows)

    fields = ["dataset_id", "figure", "panel", "configuration_id", "regime",
              "k", "T_mK", "T_K",
              "tau1", "tau2", "tau3", "g_label", "G", "uncertainty", "T_kondo_K",
              "G2_aux", "G2_aux_uncertainty", "source_file", "source_row", "source_col"]
    with (DERIVED / "canonical_iftikhar2018.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    cfgs = sorted({r["configuration_id"] for r in rows})
    from collections import Counter
    regime_rows = Counter(r["regime"] for r in rows)
    regime_cfgs = Counter()
    for c in cfgs:
        regime_cfgs[next(r["regime"] for r in rows if r["configuration_id"] == c)] += 1
    temps = sorted({round(r["T_mK"], 4) for r in rows})
    summary = dict(
        campaign="wzw_realdata_benchmark_v1", access_date=access_date,
        gate_D0=dict(all_sources_present=not missing, missing=missing,
                     n_raw_files=len(manifest),
                     n_inventoried_files=len(inv)),
        gate_D1=dict(cross_panel_checks=checks,
                     all_exact=all(c["verdict"] == "EXACT" for c in checks),
                     manual_transcription_used=False,
                     plot_digitisation_used=False),
        canonical_table=dict(rows=len(rows), columns=fields,
                             configurations=len(cfgs),
                             configurations_k2=len([c for c in cfgs if c.startswith("k2")]),
                             configurations_k3=len([c for c in cfgs if c.startswith("k3")]),
                             temperatures_mK=temps,
                             rows_with_uncertainty=sum(1 for r in rows
                                                       if r["uncertainty"] is not None),
                             rows_with_T_kondo=sum(1 for r in rows
                                                   if r["T_kondo_K"] is not None),
                             rows_by_regime=dict(regime_rows),
                             configurations_by_regime=dict(regime_cfgs)),
        known_ambiguities=[
            "DataFig6.dat rounds the temperature axis (7.8 / 12.0 mK) where "
            "DataFig2A/2B/4A/4B give 7.899 / 12.052 mK; matched to 2% for the "
            "cross-check and kept verbatim in the canonical table.",
            "DataFig2A.dat column 14 header reads 'tau_13=tau_13=0.197' (a "
            "duplicated-prefix typo in the published file); parsed as 0.197.",
            "DataFig6.dat reports G_13 (the 1&3 conductance) even when tau_2>0, "
            "so it is not the same observable as Fig2B's G_123.",
        ],
    )
    schema_path = OUT / "canonical_schema.json"
    schema = json.loads(schema_path.read_text()) if schema_path.exists() else {}
    schema.update(
        path="external_data/derived/canonical_iftikhar2018.csv", committed=False,
        reason=("derived table reproduces the numerical values of the AAAS "
                "supplementary Data File S1 almost verbatim, so it is not "
                "redistributed here; regenerate with "
                "scripts/run_realdata_acquire.py"),
        rows=len(rows), columns=fields,
        sha256=hashlib.sha256((DERIVED / "canonical_iftikhar2018.csv").read_bytes())
        .hexdigest())
    schema.setdefault("column_notes", {})["regime"] = (
        "scientific regime of the tuning: 2CK_SYMMETRIC_FIXEDPOINT_ARM, "
        "3CK_SYMMETRIC_FIXEDPOINT_ARM or CROSSOVER_ASYMMETRIC. Distinct from k, "
        "which is only the microscopic channel count")
    schema_path.write_text(json.dumps(schema, indent=2) + "\n")
    (OUT / "hash_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUT / "raw_inventory.json").write_text(json.dumps(inv, indent=2) + "\n")
    (OUT / "acquisition_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"  sources present : {len(manifest) - len(missing)}/{len(manifest)}")
    print(f"  files inventoried: {len(inv)}")
    print(f"  canonical rows   : {len(rows)}  configs: {len(cfgs)}  "
          f"temperatures: {len(temps)}")
    for c in checks:
        print(f"  [{c['verdict']:8s}] {c['comparison']}: "
              f"{c['exact_matches']}/{c['shared_points']} exact")
    ok = not missing and summary["gate_D1"]["all_exact"]
    print(f"  GATE D0 {'PASS' if not missing else 'FAIL'} | "
          f"GATE D1 {'PASS' if summary['gate_D1']['all_exact'] else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
