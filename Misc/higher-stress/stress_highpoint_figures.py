"""Numerical and figure adapter for the retained four-/five-stress readouts.

The integration worker, radial cache, native arithmetic and publication panels
are reused from render_higher_correlators. This module changes only the
position-dependent reference normalization and the six new figure families.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import math

import numpy as np
import higher_correlators as h
import reproduce_finite_width_figures as r
import render_higher_correlators as production
import render_current_alpha_heatmaps as pub
from stress_highpoint_reference import target
from gaussian_paths import GaussianReadoutEvaluator
from shared_coefficients import _atoms_from_groups
from bounded_alpha_native import evaluate_batched

NUMERICAL_VERSION="endpoint-controlled-Gaussian-intercept-v1"


def frozen_epsilons(protocol):
    """Read the unchanged, full-precision damping selections for this run."""
    path=Path(protocol["epsilon_source"])
    if r.sha(path)!=protocol["epsilon_sha256"]:
        raise ValueError("The frozen damping source changed; cached data cannot be relabelled")
    return json.loads(path.read_text())


def integrate_position(job):
    """Use the existing stable Gaussian path for the identical degree-zero term.

    Every inverse-width correction remains the native exact graph output. The
    Gaussian calculation uses the actual compiled stress polynomial, including
    the full parent/denominator readout; no CFT benchmark enters this function.
    """
    # Each process evaluates one position at a time. Limit simultaneous native
    # alpha vectors without changing the radial rule or per-column arithmetic.
    previous=production.evaluate_dag_native
    production.evaluate_dag_native=evaluate_batched
    try:index,answer=production.integrate_position(job)
    finally:production.evaluate_dag_native=previous
    output,pair,regulator,epsilon,alpha,positions,_,orders=job
    source=production.numerical_records(output,pair)
    diagnostics={}
    for oi,order in enumerate(orders):
        gaussian=GaussianReadoutEvaluator(positions,ir=.01,uv=1000.,epsilon=epsilon,
                                         regulator=regulator,order=order)
        for key,(record,_) in source.items():
            if record.get("charged_coordinates"):
                from charged_stress_adapter import TransportedGaussianEvaluator
                gaussian=TransportedGaussianEvaluator(positions,ir=.01,uv=1000.,epsilon=epsilon,
                                                      regulator=regulator,order=order)
            observable,factor=record["observable"],record["factor"]
            value=gaussian.evaluate(observable)*factor
            terms=[abs(complex(float(c[0]),float(c[1]))*gaussian.moment(
                _atoms_from_groups(groups),observable)*factor) for groups,c in observable.expression.items()]
            arithmetic=128*np.finfo(float).eps*max(1.,math.fsum(terms))
            raw=answer[key][0][oi,0].copy();raw_indicator=answer[key][1][oi,0].copy()
            difference=float(np.max(abs(raw-value)))
            allowance=float(np.max(raw_indicator))+arithmetic
            diagnostics[key+f"_order{order}"]=dict(maximum_intercept_difference=difference,
                native_roundoff_indicator=float(np.max(raw_indicator)),
                Gaussian_roundoff_indicator=float(arithmetic),within_native_indicator=bool(difference<=allowance))
            if difference>max(10*allowance,1e-9*max(1.,abs(value))):
                raise ArithmeticError("Gaussian/native intercept disagreement beyond indicators: "+key)
            answer[key][0][oi,0]=value
            answer[key][1][oi,0]=arithmetic
    path=Path(output)/"temporary_positions"/f"intercept_check_{pair}_{regulator}_{index}.json"
    r.write_json(path,dict(numerical_version=NUMERICAL_VERSION,checks=diagnostics))
    return index,answer


def aggregate(values, arithmetic, metadata, alpha, widths, positions):
    """Preserve complex population moments and form the finite-bank RMS error."""
    number=len(metadata["pattern"])
    reference=target(metadata["pair"],positions[:, :number])
    if not np.isfinite(reference).all() or np.any(reference==0):
        raise ArithmeticError("The saved bank contains a zero/nonfinite stress reference")
    low,high=values[0]/reference,values[1]/reference
    uncertainty=abs(high-low)+(arithmetic[0]+arithmetic[1])/abs(reference)
    error=np.empty((len(alpha),len(widths)));sensitivity=np.empty_like(error)
    for start in range(0,len(widths),24):
        selected=widths[start:start+24]
        with np.errstate(under="ignore"):
            error[:,start:start+24]=10.**r.log_rms(r.horner(high,selected)-1.)
            sensitivity[:,start:start+24]=10.**r.log_rms(r.horner(uncertainty,selected))
    sensitivity+=128*np.finfo(float).eps*np.maximum(1.,error)
    if not np.isfinite(error).all() or not np.isfinite(sensitivity).all():
        raise ArithmeticError("Nonfinite numerical stress aggregate: "+metadata["name"])
    valid=(sensitivity<.01*error)|((error==0)&(sensitivity==0))
    data=dict(E=error,numerical_sensitivity=sensitivity,valid=valid,alpha=alpha,L=widths,
              **r.optimal_sets(error,sensitivity,alpha))
    residual=high.copy();residual[0]-=1.
    common_scale=np.maximum(np.max(abs(residual),axis=(0,2)),np.finfo(float).tiny)
    residual/=common_scale[None,:,None]
    polynomial=np.zeros((2*len(residual)-1,len(alpha)))
    for i in range(len(residual)):
        for j in range(len(residual)):
            polynomial[i+j]+=np.mean((residual[i]*residual[j].conjugate()).real,axis=-1)
    return data,polynomial,2*np.log10(common_scale),reference


def evaluate(output,pairs,numbers,workers,progress,smoke=False,sides=("W","C")):
    protocol=json.loads((output/"stress_protocol.json").read_text())
    registry=json.loads((output/"channel_registry.json").read_text())
    alpha=np.asarray(protocol["alpha"]);widths=np.asarray(protocol["L"],dtype=np.int64)
    positions=np.asarray([[complex(*z) for z in row] for row in protocol["positions"]])
    checkpoint=output/("smoke_grids" if smoke else "temporary_grids");checkpoint.mkdir(exist_ok=True)
    if smoke:
        alpha=alpha[[30,54,70]];widths=np.array([1,256,262144]);positions=positions[:2]
    epsilons=frozen_epsilons(protocol)
    for pair in pairs:
        selected={key:row for key,row in registry.items() if row["pair"]==pair and len(row["pattern"]) in numbers and row["side"] in sides}
        expected={f"{pair}_{side}_{'T'*number}" for side in sides for number in numbers}
        if not smoke and set(selected)!=expected:
            raise RuntimeError("Both unchanged readouts are required before publication: "+pair)
        if not selected:raise RuntimeError("No compiled readouts selected")
        for ri,regulator in enumerate(r.REGULATORS,1):
            if smoke and ri!=1:continue
            stamp=checkpoint/f"{pair}_R{ri}_complete.json"
            previous=json.loads(stamp.read_text()) if stamp.exists() else {}
            missing={}
            for key,metadata in selected.items():
                path=checkpoint/f"{key}_R{ri}.npz"
                compatible=False
                if path.exists() and previous.get("numerical_version")==NUMERICAL_VERSION:
                    with np.load(path) as data:
                        compatible=(np.array_equal(data["alpha"],alpha) and np.array_equal(data["L"],widths)
                                    and "compiled_sha256" in data and data["compiled_sha256"].item()==metadata["sha256"])
                if not compatible:missing[key]=metadata
            if not missing:continue
            # Separate immutable input registries let completed direct-model
            # data be reused later while the large coset compiler is running.
            signature=hashlib.sha256(repr(sorted((key,row["sha256"]) for key,row in missing.items())).encode()).hexdigest()[:16]
            bank=output/"numerical_inputs"/(pair+"_"+signature)
            bank.mkdir(parents=True,exist_ok=True)
            r.write_json(bank/"channel_registry.json",missing)
            epsilon=epsilons[pair][regulator]["epsilon_B"]
            jobs=[(str(bank),pair,regulator,epsilon,alpha,point,index,tuple(protocol["orders"]))
                  for index,point in enumerate(positions)]
            collected={}
            # Large immutable graphs/plans also occupy memory independently of
            # the bounded alpha buffers. Keep one such worker resident.
            actual_workers=1 if max(row["graph_nodes"] for row in missing.values())>1000000 else workers
            with progress.task(f"Integrate SU({pair[0]})_{pair[1]} T4/T5 R{ri}",
                               total=len(jobs),unit="position configurations") as task:
                with ProcessPoolExecutor(max_workers=actual_workers) as pool:
                    futures=[pool.submit(integrate_position,job) for job in jobs]
                    for future in as_completed(futures):
                        index,result=future.result()
                        for key,(values,arithmetic) in result.items():
                            if key not in collected:
                                collected[key]=(np.zeros(values.shape+(len(positions),),complex),
                                                np.zeros(arithmetic.shape+(len(positions),),float))
                            collected[key][0][...,index]=values
                            collected[key][1][...,index]=arithmetic
                        task.advance()
            polynomial_path=output/f"{pair}_R{ri}_error_polynomials{'_smoke' if smoke else ''}.npz"
            polynomials={}
            if polynomial_path.exists():
                with np.load(polynomial_path) as saved:
                    if np.array_equal(saved["alpha"],alpha) and np.array_equal(saved["L"],widths):
                        polynomials={key:saved[key] for key in saved.files if key not in ("alpha","L")}
            diagnostics=previous.get("channels",{}) if previous.get("numerical_version")==NUMERICAL_VERSION else {}
            for key,metadata in missing.items():
                data,coefficients,log_scale,reference=aggregate(*collected[key],metadata,alpha,widths,positions)
                np.savez_compressed(checkpoint/f"{key}_R{ri}.npz",**data,compiled_sha256=metadata["sha256"])
                polynomials[key]=coefficients;polynomials[key+"_log10_scale"]=log_scale
                relative=np.divide(data["numerical_sensitivity"],data["E"],out=np.zeros_like(data["E"]),where=data["E"]>0)
                diagnostics[key]=dict(summary=pub.describe(data),invalid_cells=int((~data["valid"]).sum()),
                    max_relative_sensitivity=float(relative.max()),
                    minimum_absolute_reference=float(abs(reference).min()),
                    maximum_absolute_reference=float(abs(reference).max()))
            np.savez_compressed(polynomial_path,alpha=alpha,L=widths,**polynomials)
            r.write_json(stamp,dict(completed=True,pair=pair,regulator=regulator,epsilon_B=epsilon,
                orders=protocol["orders"],positions=len(positions),shape=[len(alpha),len(widths)],channels=diagnostics,
                numerical_workers=actual_workers,native_alpha_buffer_budget_bytes=2*1024**3,
                numerical_version=NUMERICAL_VERSION,
                numerical_backend="Existing native c_j for j>=1; existing endpoint-controlled GaussianReadoutEvaluator for c_0 of the same full stress readout"))
            if not smoke:
                from summarize_higher_alpha import summarize_bank
                summary_path=output/"alpha_comparisons"/f"{pair}_R{ri}.json.gz"
                if summary_path.exists():summary_path.unlink()
                summarize_bank(output,pair,ri)
            # Generated checkpoints only, after the complete aggregate is safe.
            cache=(bank/"temporary_positions").resolve()
            assert cache.parent==bank.resolve()
            for path in cache.glob(f"{pair}_{regulator}_*.npz"):path.unlink()


def caption(pair,number,bank,epsilons):
    observable="T"*number;stem=f"su{pair[0]}_k{pair[1]}_{observable}"
    lines=[r"\begin{figure}[p]\centering"]
    for ri in (1,2,3):
        for side in ("W","C"):
            lines += [r"\begin{subfigure}[t]{.48\textwidth}\centering",
                r"\includegraphics[width=\linewidth]{panels/"+f"{stem}_{side}_R{ri}.pdf"+"}",
                r"\caption{$\mathrm "+side+f"$, $R^{ri}$: "+pub.optimum_label(pub.describe(bank[side,ri]))+".}",
                r"\label{fig:stress-high-"+stem+f"-{side}-R{ri}"+"}",r"\end{subfigure}"]
            if side=="W":lines.append(r"\hfill")
        lines.append(r"\par\smallskip")
    lines.append(r"\input{scale_"+stem+".tex}")
    n,k=map(int,pair)
    text=(r"$\langle "+observable+r"\rangle$: $\mathrm W=SU("+str(n)+")_"+str(k)
        +r"$ versus $\mathrm C=SU("+str(n*k)+r")_1/SU("+str(k)+")_"+str(n)+r"$. "
        +r"Ordinary population moments, including disconnected terms. "
        +r"Relative RMS $E=[64^{-1}\sum_s|\mu_{X,s}/\mu_{\rm CFT,s}-1|^2]^{1/2}$ "
        +r"uses the full Virasoro vacuum reference and complex separations. "
        +r"64 unit-disk configurations extend the preserved pairs/triples with fixed independent points; no separation cut. "
        +r"Shared frequencies/common scalar phases, draft asymmetric ghosts, full same-parent affine coset stress. "
        +r"$p_-=.01$, $p_+=1000$; fixed TT-selected $\epsilon_B$ for $R^1,R^2,R^3$: "
        +", ".join(f"{epsilons[reg]['epsilon_B']:.12g}" for reg in r.REGULATORS)+r". "
        +r"91 sampled $\alpha\in[-1.5,1.5]$ and 301 integer widths $L\in[1,2^{18}]$. "
        +r"Shared full-range viridis scale. White: resolved unique sampled minima; hatching: $E\leq1.05\min_\alpha E$. "
        +r"Stippling: order-24/40 numerical indicator above 1\% of $E$; $\dagger$: omitted unresolved widths. "
        +r"Subcaption ranges describe the optimum across widths, not confidence intervals. Indicators are numerical sensitivities, not network variances.")
    lines += [r"\caption{"+text+"}",r"\label{fig:stress-high-"+stem+"}",r"\end{figure}\clearpage"]
    return "\n".join(lines)+"\n"


def render(output,pairs,numbers,progress):
    protocol=json.loads((output/"stress_protocol.json").read_text())
    epsilons=frozen_epsilons(protocol)
    directory=output/"figures";(directory/"panels").mkdir(parents=True,exist_ok=True)
    shutil.copy2(r.DESTINATION.parents[1]/"jheppub.sty",directory/"jheppub.sty")
    manifest_path=output/"stress_figure_manifest.json"
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    selections=[(pair,number) for pair in pairs for number in numbers]
    with progress.task("Render matched T4/T5 heatmap families",total=len(selections),unit="six-panel figures") as task:
        for pair,number in selections:
            observable="T"*number;stem=f"su{pair[0]}_k{pair[1]}_{observable}";bank={}
            for side in ("W","C"):
                for ri in (1,2,3):
                    with np.load(output/"temporary_grids"/f"{pair}_{side}_{observable}_R{ri}.npz") as data:
                        bank[side,ri]={key:data[key] for key in data.files}
            display=pub.display_for(bank);pub.LABELS[observable]=observable
            pub.shared_scale(directory,observable,display)
            shutil.copy2(directory/f"scale_{observable}.tex",directory/f"scale_{stem}.tex")
            panels=[]
            for (side,ri),data in bank.items():
                path=directory/"panels"/f"{stem}_{side}_R{ri}.pdf"
                pub.windowed_panel(data,path,display,(-1.5,1.5))
                panels.append(dict(side=side,regulator=ri,source=str(path),sha256=r.sha(path),
                    filename=f"{observable.lower()}_{side}_su{pair[0]}_k{pair[1]}_R{ri}.pdf",
                    summary=pub.describe(data),invalid_cells=int((~data["valid"]).sum())))
            fragment=caption(pair,number,bank,epsilons[pair])
            (directory/(stem+".tex")).write_text(pub.preamble()+fragment+r"\end{document}",encoding="utf-8")
            pub.compile_tex(directory,stem)
            log=(directory/(stem+".compiler.log")).read_text(encoding="utf-8")
            if "Float too large" in log or "Overfull" in log:
                raise ArithmeticError("Figure caption layout needs repair: "+stem)
            manifest=[row for row in manifest if row["stem"]!=stem]
            manifest.append(dict(pair=pair,number=number,observable=observable,stem=stem,
                filename=f"{observable.lower()}_su{pair[0]}_k{pair[1]}.pdf",panels=panels,display=display))
            r.write_json(manifest_path,manifest);task.advance()


def preview_direct(output,destination,pairs,numbers,progress,coset_deferred=False):
    """Publish computed W panels while explicitly leaving coset coverage pending.

    These previews share a scale over the three W regulators. Final matched
    figures use a new common W/C scale. Every error and optimum is unchanged.
    """
    from verify_higher_publication import ensure_original_tt_entry,pdf_info
    protocol=json.loads((output/"stress_protocol.json").read_text())
    epsilons=frozen_epsilons(protocol);base=output/"figures"/"direct_preview"
    base.mkdir(parents=True,exist_ok=True);records=[];atlas_fragments=[]
    selections=[(pair,number) for pair in pairs for number in numbers]
    with progress.task("Render completed direct stress previews",total=len(selections),unit="figures") as task:
        for pair,number in selections:
            observable="T"*number;stem=f"direct_preview_{observable.lower()}_su{pair[0]}_k{pair[1]}"
            folder=base/pair;(folder/"panels").mkdir(parents=True,exist_ok=True)
            shutil.copy2(destination.parents[1]/"jheppub.sty",folder/"jheppub.sty")
            bank={}
            for ri in (1,2,3):
                with np.load(output/"temporary_grids"/f"{pair}_W_{observable}_R{ri}.npz") as data:
                    bank[ri]={key:data[key] for key in data.files}
            display=pub.display_for(bank);pub.LABELS[observable]=observable
            pub.shared_scale(folder,observable,display)
            lines=[r"\begin{figure}[p]\centering"];panels=[]
            for ri,data in bank.items():
                filename=f"{observable.lower()}_W_su{pair[0]}_k{pair[1]}_R{ri}.pdf"
                path=folder/"panels"/filename
                pub.windowed_panel(data,path,display,(-1.5,1.5))
                for suffix in (".pdf",".png"):
                    shutil.copy2(path.with_suffix(suffix),destination/Path(filename).with_suffix(suffix))
                panels.append(dict(regulator=ri,filename=filename,sha256=r.sha(path),summary=pub.describe(data)))
                lines.extend([r"\begin{subfigure}[t]{.48\textwidth}\centering",
                    r"\includegraphics[width=\linewidth]{panels/"+filename+"}",
                    r"\caption{$\mathrm W$, $R^"+str(ri)+"$: "+pub.optimum_label(pub.describe(data))+".}",
                    r"\end{subfigure}\par\smallskip"])
            lines.append(r"\input{scale_"+observable+".tex}")
            n,k=map(int,pair)
            text=(r"Direct $\mathrm W=SU("+str(n)+")_"+str(k)+r"$, $\langle "+observable+r"\rangle$. "
                +(r"Direct-only result; coset calculations are deferred. " if coset_deferred else r"Direct-only preview; the matched coset computation is pending. ")
                +r"$E=[64^{-1}\sum_s|\mu_s/\mu_{\rm CFT,s}-1|^2]^{1/2}$ uses the full ordinary Virasoro moment. "
                +r"The preserved 64 disk configurations, shared frequencies/phases and asymmetric ghosts are used. "
                +r"$p_-=.01$, $p_+=1000$; fixed $\epsilon_B$: "
                +", ".join(f"{epsilons[pair][reg]['epsilon_B']:.12g}" for reg in r.REGULATORS)+r". "
                +r"91 sampled $\alpha\in[-1.5,1.5]$ and 301 integer widths $L\in[1,2^{18}]$. "
                +(r"The color scale is common to the three direct panels. " if coset_deferred else r"This preview scale is common to the three direct panels; the final matched figure will share its scale with the coset. ")
                +r"White: resolved unique sampled minimum; hatching: the 5\% RMS set. A dagger marks unresolved widths. "
                +r"Stippling marks numerical indicators above 1\% of $E$. "
                +r"Numerical indicators are quadrature/arithmetic sensitivities, not network-sampling errors.")
            lines.extend([r"\caption{"+text+"}",r"\end{figure}\clearpage"])
            fragment="\n".join(lines)+"\n"
            (folder/(stem+".tex")).write_text(pub.preamble()+fragment+r"\end{document}",encoding="utf-8")
            pub.compile_tex(folder,stem)
            if any(word in (folder/(stem+".compiler.log")).read_text() for word in ("Float too large","Overfull")):
                raise ArithmeticError("Direct preview layout needs repair: "+stem)
            assert pdf_info(folder/(stem+".pdf"))["pages"]==1
            shutil.copy2(folder/(stem+".pdf"),destination/(stem+".pdf"))
            shutil.copy2(folder/(stem+"_preview-1.png"),destination/(stem+"_preview.png"))
            absolute=fragment.replace("panels/",folder.as_posix()+"/panels/")
            scale=(folder/("scale_"+observable+".tex")).read_text().replace("panels/",folder.as_posix()+"/panels/")
            atlas_fragments.append(absolute.replace(r"\input{scale_"+observable+".tex}",scale))
            records.append(dict(pair=pair,observable=observable,filename=stem+".pdf",panels=panels,display=display))
            task.advance()
    shutil.copy2(destination.parents[1]/"jheppub.sty",base/"jheppub.sty")
    atlas="direct_stress_previews_atlas"
    (base/(atlas+".tex")).write_text(pub.preamble()+"\n".join(atlas_fragments)+r"\end{document}",encoding="utf-8")
    pub.compile_tex(base,atlas,preview=False)
    assert pdf_info(base/(atlas+".pdf"))["pages"]==len(records)
    shutil.copy2(base/(atlas+".pdf"),destination/(atlas+".pdf"))
    html=["<!-- stress-direct-preview:begin -->",("<h2>Direct TTTT and TTTTT results; cosets deferred</h2>" if coset_deferred else "<h2>Computed direct TTTT and TTTTT previews</h2>"),
        ("<p>The completed delivery contains the six direct W families. Coset calculations are stopped and deferred to a future run. Color scales are shared across the three W regulators within each family.</p>" if coset_deferred else "<p>Direct W results are available. The six matched W/C families remain incomplete while coset calculations run. Preview scales are shared across the three W regulators only; final matched figures use a W/C scale.</p>"),
        "<p><a href='direct_stress_previews_atlas.pdf'>Direct-only atlas</a> | <a href='direct_stress_preview_manifest.json'>Protocol and provenance</a></p>",
        "<table><tr><th>Direct target</th><th>Moment</th><th>Preview figure</th><th>R1</th><th>R2</th><th>R3</th></tr>"]
    for record in records:
        pair=record["pair"]
        html.append(f"<tr><td>SU({pair[0]})<sub>{pair[1]}</sub></td><td>{record['observable']}</td><td><a href='{record['filename']}'>Open</a></td>"+
            "".join(f"<td><a href='{panel['filename']}'>W</a></td>" for panel in record["panels"])+"</tr>")
    html.extend(["</table>","<!-- stress-direct-preview:end -->"])
    current=ensure_original_tt_entry(destination);block="\n".join(html)
    if "<!-- stress-direct-preview:begin -->" in current:
        current=re.sub(r"<!-- stress-direct-preview:begin -->.*?<!-- stress-direct-preview:end -->",lambda match:block,current,flags=re.S)
    else:current+="\n"+block
    r.write_json(output/"direct_preview_verification.json",dict(passed=True,matched_publication_complete=False,
        direct_delivery_complete=coset_deferred,coset_status="deferred" if coset_deferred else "pending",
        direct_families=len(records),direct_panels=3*len(records),figures=records,
        original_TT_gallery_entry_verified=True,source_protocol_sha256=r.sha(output/"stress_protocol.json"),
        protocol=protocol,exact_damping=epsilons))
    shutil.copy2(output/"direct_preview_verification.json",destination/"direct_stress_preview_manifest.json")
    for href in re.findall(r"href=['\"]([^'\"]+)",current):
        assert href.startswith(("http:","https:","#")) or (destination/href).exists(),href
    (destination/"additional_correlators_index.html").write_text(current,encoding="utf-8")


def publish(output,destination,progress,cleanup=False,allow_partial=False):
    """Append a scoped gallery section and preserve every earlier family."""
    from verify_higher_publication import ensure_original_tt_entry,pdf_info
    figures=json.loads((output/"stress_figure_manifest.json").read_text())
    if not figures:raise RuntimeError("No completed matched family is available")
    complete=len(figures)==6
    if not complete and not allow_partial:
        raise RuntimeError("All six stress families are required for final installation; use --publish-available for explicitly partial delivery")
    from report_higher_findings import read_banks,check_retained_pixels
    banks=read_banks(output,progress)
    pixel_check=check_retained_pixels(output,banks,progress)
    with gzip.open(output/"stress_saved_power_checks.json.gz","wt",encoding="utf-8") as stream:
        json.dump(pixel_check,stream)
    source=output/"figures";installed=[];sizes=set();fragments=[]
    with progress.task("Install and verify stress four-/five-point figures",total=len(figures),unit="families") as task:
        for row in figures:
            stem=row["stem"];prefix=Path(row["filename"]).stem
            shutil.copy2(source/(stem+".pdf"),destination/row["filename"])
            shutil.copy2(source/(stem+"_preview-1.png"),destination/(prefix+"_preview.png"))
            body=(source/(stem+".tex")).read_text().split(r"\begin{document}",1)[1].rsplit(r"\end{document}",1)[0]
            for panel in row["panels"]:
                for suffix in (".pdf",".png"):
                    shutil.copy2(Path(panel["source"]).with_suffix(suffix),destination/Path(panel["filename"]).with_suffix(suffix))
                assert r.sha(destination/panel["filename"])==panel["sha256"]
                info=pdf_info(destination/panel["filename"]);assert info["pages"]==1;sizes.add(info["points"])
                body=body.replace("panels/"+Path(panel["source"]).name,"figures/finite_width/"+panel["filename"])
            gradient=destination/(prefix+"_gradient.png")
            shutil.copy2(source/"panels"/f"gradient_{row['observable']}.png",gradient)
            scale=(source/f"scale_{stem}.tex").read_text().replace(
                f"panels/gradient_{row['observable']}.png","figures/finite_width/"+gradient.name)
            (destination/(prefix+"_scale.tex")).write_text(scale,encoding="utf-8")
            body=body.replace("scale_"+stem+".tex","figures/finite_width/"+prefix+"_scale.tex")
            (destination/(prefix+"_figure.tex")).write_text(body,encoding="utf-8")
            fragments.append((source/(stem+".tex")).read_text().split(r"\begin{document}",1)[1].rsplit(r"\end{document}",1)[0])
            assert pdf_info(destination/row["filename"])["pages"]==1
            installed.append(dict(**row,installed_sha256=r.sha(destination/row["filename"])));task.advance()
    assert len(sizes)==1
    # Preserve every sampled optimum and tie/candidate set before deleting
    # expendable numerical grids. These are RMS, not MSE, near-optimal sets.
    optima=output/"stress_four_five_optima.csv.gz"
    with gzip.open(optima,"wt",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["pair","moment","presentation","regulator","L","resolved_alpha_star",
                         "exact_minimizers","numerical_candidates","5percent_RMS_set","minimum_RMS"])
        for row in figures:
            for panel in row["panels"]:
                path=output/"temporary_grids"/f"{row['pair']}_{panel['side']}_{row['observable']}_R{panel['regulator']}.npz"
                with np.load(path) as data:
                    for j,width in enumerate(data["L"]):
                        star=data["alpha_star"][j]
                        sets=[";".join(f"{value:.17g}" for value in data["alpha"][data[field][:,j]])
                              for field in ("exact_minimizer_mask","unresolved_candidate_mask","near_optimal_mask")]
                        writer.writerow([row["pair"],row["observable"],panel["side"],panel["regulator"],int(width),
                                         float(star) if np.isfinite(star) else "",*sets,float(data["minimum_error"][j])])
    shutil.copy2(optima,destination/optima.name)
    shutil.copy2(output/"stress_saved_power_checks.json.gz",destination/"stress_saved_power_checks.json.gz")
    (source/"stress_four_five_atlas.tex").write_text(pub.preamble()+"\n".join(fragments)+r"\end{document}",encoding="utf-8")
    with progress.task("Compile available matched stress atlas",total=1,unit="PDF") as task:
        pub.compile_tex(source,"stress_four_five_atlas",preview=False)
        assert pdf_info(source/"stress_four_five_atlas.pdf")["pages"]==len(figures)
        shutil.copy2(source/"stress_four_five_atlas.pdf",destination/"finite_width_stress_four_five_atlas.pdf");task.advance()
    section=["<!-- stress-four-five:begin -->","<h2 id='stress-four-five'>Four- and five-point stress correlators</h2>",
        "<p>Full ordinary moments, including disconnected contributions. Same fixed law, regulators and damping; relative complex RMS against the position-dependent Virasoro reference on 64 saved disk configurations.</p>",
        f"<p>Available: {len(figures)} of 6 requested matched families. "+("The requested atlas is complete." if complete else "Remaining coset computations are pending.")+"</p>",
        "<p><a href='finite_width_stress_four_five_atlas.pdf'>Available matched stress atlas</a> | <a href='stress_four_five_manifest.json'>Protocol and figure provenance</a> | <a href='stress_four_five_optima.csv.gz'>Compressed optimum and near-optimum sets</a> | <a href='stress_saved_power_checks.json.gz'>Saved-power consistency checks</a></p>"]
    for pair in ("23","24","34"):
        if not any(row["pair"]==pair for row in figures):continue
        n,k=map(int,pair)
        section.append(f"<h3>W: SU({n})<sub>{k}</sub>; C: SU({n*k})<sub>1</sub>/SU({k})<sub>{n}</sub></h3><table><tr><th>Moment</th><th>Six-panel figure</th><th>R1 W/C</th><th>R2 W/C</th><th>R3 W/C</th></tr>")
        for row in sorted((row for row in figures if row["pair"]==pair),key=lambda row:row["number"]):
            obs=row["observable"];section.append(f"<tr><td>{obs}</td><td><a href='{row['filename']}'>Open</a></td>")
            for ri in (1,2,3):
                section.append("<td>"+" / ".join(f"<a href='{obs.lower()}_{side}_su{n}_k{k}_R{ri}.pdf'>{side}</a>" for side in ("W","C"))+"</td>")
            section.append("</tr>")
        section.append("</table>")
    section.append("<!-- stress-four-five:end -->")
    text=ensure_original_tt_entry(destination)
    if complete:
        text=re.sub(r"<!-- stress-direct-preview:begin -->.*?<!-- stress-direct-preview:end -->","",text,flags=re.S)
    block="\n".join(section)
    if "<!-- stress-four-five:begin -->" in text:
        text=re.sub(r"<!-- stress-four-five:begin -->.*?<!-- stress-four-five:end -->",lambda match:block,text,flags=re.S)
    else:text+="\n"+block
    saved_protocol=json.loads((output/"stress_protocol.json").read_text())
    epsilons=frozen_epsilons(saved_protocol)
    registry=json.loads((output/"channel_registry.json").read_text())
    r.write_json(destination/"stress_four_five_manifest.json",dict(
        protocol=saved_protocol,figures=installed,completed=complete,requested_families=6,
        compiled_readouts=registry,compiled_registry_sha256=r.sha(output/"channel_registry.json"),
        exact_damping={pair:{reg:epsilons[pair][reg]["epsilon_B"] for reg in r.REGULATORS} for pair in ("23","24","34")},
        compiled_readouts_retained=True,live_draft_edited=False))
    for href in re.findall(r"href=['\"]([^'\"]+)",text):
        assert href.startswith(("http:","https:","#")) or (destination/href).exists(),href
    (destination/"additional_correlators_index.html").write_text(text,encoding="utf-8")
    r.write_json(output/"publication_verification.json",dict(passed=True,completed=complete,
        families=len(figures),panels=6*len(figures),requested_families=6,
        cleanup_deferred=bool(cleanup and not complete),
        panel_points=next(iter(sizes)),original_TT_links_verified=True,figures=installed))
    if cleanup and complete:
        for directory_name in ("temporary_grids","smoke_grids"):
            directory=(output/directory_name).resolve();assert directory.parent==output.resolve()
            for path in directory.glob("*.npz"):path.unlink()
