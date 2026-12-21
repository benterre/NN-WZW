"""Report completed figures and unfinished high-point channels without rerunning them."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re
import shutil
import numpy as np

import reproduce_finite_width_figures as r
from verify_higher_publication import ensure_original_tt_entry,pdf_info

OUTPUT=Path(__file__).resolve().parent/"finite-width-stress-four-five-20261029-v1"


def read_optional(path,default):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default


def report(output,destination,progress,final=False):
    budget=read_optional(output/"campaign_budget.json",{})
    publication=read_optional(output/"publication_verification.json",{})
    stopped=read_optional(output/"user_stop.json",{})
    cleanup=read_optional(output/"coset_cleanup_manifest.json",{})
    if final and datetime.now(timezone.utc).timestamp()*1000 < budget["deadline_unix_ms"] and not publication.get("completed"):
        raise ValueError("The computation budget is still active; use an interim report")
    registry=read_optional(output/"channel_registry.json",{})
    direct=read_optional(output/"direct_preview_verification.json",{})
    rows=[];full_families={(row["pair"],row["observable"]):row for row in publication.get("figures",[])}
    with progress.task("Verify requested high-point channel coverage",total=12,unit="channels") as task:
        for pair in ("23","24","34"):
            for number in (4,5):
                observable="T"*number
                for side in ("W","C"):
                    key=f"{pair}_{side}_{observable}";record=registry.get(key)
                    compiled=bool(record and Path(record["path"]).exists())
                    if compiled and r.sha(record["path"])!=record["sha256"]:
                        raise IOError("Compiled readout changed: "+key)
                    grids=[]
                    for ri in (1,2,3):
                        path=output/"temporary_grids"/f"{key}_R{ri}.npz"
                        if path.exists():
                            with np.load(path) as data:
                                assert data["E"].shape==(91,301)
                                assert len(set(data["L"]))==301 and len(set(data["alpha"]))==91
                                assert record and data["compiled_sha256"].item()==record["sha256"]
                            grids.append(ri)
                    matched=(pair,observable) in full_families
                    preview=next((row for row in direct.get("figures",[])
                        if row["pair"]==pair and row["observable"]==observable),None) if side=="W" else None
                    if matched:
                        installed=full_families[pair,observable]
                        if r.sha(destination/installed["filename"])!=installed["installed_sha256"]:
                            raise IOError("Published matched figure changed")
                    if preview:
                        assert pdf_info(destination/preview["filename"])["pages"]==1
                        for panel in preview["panels"]:
                            expected=(next(p["sha256"] for p in full_families[pair,observable]["panels"]
                                if p["side"]=="W" and p["regulator"]==panel["regulator"]) if matched else panel["sha256"])
                            assert r.sha(destination/panel["filename"])==expected
                    rows.append(dict(pair=pair,presentation=side,observable=observable,
                        exact_readout_compiled=compiled,verified_grid_regulators=grids,
                        direct_preview_published=bool(preview),matched_figure_published=matched,
                        completed=matched or bool(preview and len(grids)==3)))
                    task.advance()
    title=("DIRECT HIGH-POINT RESULTS — COSETS DEFERRED" if stopped else "ONE-DAY HIGH-POINT RESULTS") if final else "INTERIM HIGH-POINT RESULTS — COMPUTATION CONTINUES"
    lines=[title,"", "W targets: SU(2)_3, SU(2)_4, SU(3)_4.",
        "C targets: SU(6)_1/SU(3)_2, SU(8)_1/SU(4)_2, SU(12)_1/SU(4)_3.",
        "Ordinary full TTTT/TTTTT moments; no connected subtraction.",
        "Same fixed law, 64 configurations, 91 alpha values and 301 integer widths L.",
        "Direct-only figures share scales across three W regulators within each family.",
        f"Original one-day cutoff (UTC): {budget.get('deadline_utc')}","",
        "pair | presentation | moment | computed grids | published form | status"]
    for row in rows:
        form="matched W/C" if row["matched_figure_published"] else "direct figure" if row["direct_preview_published"] else "none"
        lines.append(f"{row['pair']} | {row['presentation']} | {row['observable']} | "
            f"{len(row['verified_grid_regulators'])}/3 | {form} | "+("complete" if row["completed"] else "DEFERRED" if stopped else "UNFINISHED"))
    lines.extend(["", "The exact coset calculations reached execution/memory guards. No missing C arrays were inferred or relabelled.",
        "C23 T4 has a saved 968900-term conditional polynomial (about 7.1MB gzip). Its ideal Cauchy-limit check passed at two validation configurations to 3.3e-13; this is not a finite-regulator numerical result.",
        (f"Direct compressed grids and compact compiled readouts are preserved. Bulk unfinished execution states removed: {cleanup.get('deleted_bytes',0)} bytes." if cleanup else "Compiled readouts and compressed execution states are preserved."),
        "Numerical sensitivities compare radial orders 24/40 and arithmetic indicators; they are not full-network Monte Carlo uncertainties.",
        "", "Re-render the completed direct figures without new integrals:",
        r".\.venv\Scripts\python.exe stress_highpoints.py --stage preview-direct --coset-deferred"])
    prefix="" if final else "INTERIM_"
    text_path=output/(prefix+"HIGH_POINT_RESULTS.txt")
    text_path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    result=dict(final=final,coset_status="deferred by user" if stopped else "unfinished",direct_delivery_complete=all(row["completed"] for row in rows if row["presentation"]=="W"),all_requested_comparisons_complete=all(row["matched_figure_published"] for row in rows),
        completed_channels=sum(row["completed"] for row in rows),unfinished_channels=[row for row in rows if not row["completed"]],
        channels=rows,budget=budget,registry_sha256=r.sha(output/"channel_registry.json"),
        protocol_sha256=r.sha(output/"stress_protocol.json"),report=str(text_path))
    json_path=output/(prefix+"high_point_results.json");r.write_json(json_path,result)
    shutil.copy2(text_path,destination/text_path.name);shutil.copy2(json_path,destination/json_path.name)
    current=ensure_original_tt_entry(destination)
    block=("<!-- stress-budget-summary:begin --><h2>High-point computation status</h2><p>"
        +("Direct delivery complete; coset calculations are stopped and deferred. " if stopped and final else "One-day run concluded. " if final else "Computation continues within the one-day budget. ")
        +f"{result['completed_channels']} of 12 presentation/moment channels have completed published plots. "
        +f"<a href='{text_path.name}'>Completed and unfinished channels</a> | <a href='{json_path.name}'>Machine-readable coverage</a>. "
        +"Missing coset results remain explicitly unfinished.</p><!-- stress-budget-summary:end -->")
    if "<!-- stress-budget-summary:begin -->" in current:
        current=re.sub(r"<!-- stress-budget-summary:begin -->.*?<!-- stress-budget-summary:end -->",lambda match:block,current,flags=re.S)
    else:current+="\n"+block
    (destination/"additional_correlators_index.html").write_text(current,encoding="utf-8")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--final",action="store_true")
    args=parser.parse_args()
    with r.progress_run("High-point coverage report","Verify published outputs; never fill missing channels") as progress:
        result=report(args.output.resolve(),r.DESTINATION,progress,args.final)
    r.write_json(args.output/("final_report_lifecycle.json" if args.final else "interim_report_lifecycle.json"),
        dict(completed=True,final=args.final,all_requested_comparisons_complete=result["all_requested_comparisons_complete"]))
    print(f"{result['completed_channels']}/12 channels published; remaining channels are explicitly unfinished.")


if __name__=="__main__":main()
