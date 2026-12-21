"""JJ/TJ/TT six-panel figures with white optima and unclipped global scales.

Uses the existing publication panel renderer and saved RMS/optimality arrays.
There is one common full-range log normalization for each six-panel family.
Numerical optimum labels, descriptions and lettering belong to LaTeX only.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import gzip
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from wzw_progress import progress_run
from figure_studio.tt_biphase import REGULATORS
from render_manuscript_tt_heatmaps import panel, optimal_sets, STYLE, PANEL_INCHES
from grid_tools import cell_edges
from run_current_alpha_heatmaps import OUTPUT as DATA, TT, OBSERVABLES
from run_tt_gaussian_relative_table import json_write

OUTPUT = DATA/"publication"
LABELS = {"J1J1": r"J^1J^1", "J2J2": r"J^2J^2", "J3J3": r"J^3J^3",
          "TJ1": r"TJ^1", "TJ2": r"TJ^2", "TJ3": r"TJ^3", "TT": "TT"}


def restrict_alpha(original, alpha_bounds):
    """Crop evaluated nodes and recompute sampled optimum sets on that interval."""
    alpha = original["alpha"]
    keep = (alpha >= alpha_bounds[0]-1e-12) & (alpha <= alpha_bounds[1]+1e-12)
    if keep.sum() < 2:
        raise ValueError("The alpha interval must contain at least two saved nodes")
    narrowed = dict(alpha=alpha[keep], L=original["L"], E=original["E"][keep],
        valid=original["valid"][keep], numerical_sensitivity=original["numerical_sensitivity"][keep])
    narrowed.update(optimal_sets(narrowed["E"], narrowed["numerical_sensitivity"], narrowed["alpha"]))
    return narrowed


def load_family(observable, alpha_bounds=None):
    bank, sources = {}, {}
    for ri, regulator in enumerate(REGULATORS, 1):
        summary = None if observable == "TT" else json.loads((DATA/f"summary_{regulator}.json").read_text())
        for presentation in ("W", "C"):
            source = (TT/f"tt_{presentation}_R{ri}_data.npz" if observable == "TT" else
                      DATA/summary["panels"][presentation+"_"+observable]["file"])
            with np.load(source, allow_pickle=False) as archive:
                bank[presentation, ri] = {key: archive[key] for key in archive.files}
            if alpha_bounds is not None:
                bank[presentation, ri] = restrict_alpha(bank[presentation, ri], alpha_bounds)
            sources[presentation+f"_R{ri}"] = str(source)
    return bank, sources


def windowed_panel(data, path, display, alpha_bounds):
    """Use the established panel geometry with ticks fitted to a smaller window.

    The old panel helper is frozen in numerical provenance. Keep it unchanged;
    this presentation-only variant uses its style, geometry and cell-edge API.
    """
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=PANEL_INCHES)
    fig.subplots_adjust(left=.18, right=.95, bottom=.26, top=.94)
    x_edges = 2.**cell_edges(np.log2(data["L"]))
    y_edges = cell_edges(data["alpha"])
    positive = data["E"] > 0.
    colors = np.full(data["E"].shape, np.nan)
    colors[positive] = np.log10(data["E"][positive])
    cmap = plt.get_cmap(display["colormap"]).copy()
    cmap.set_bad(display["zero_color"])
    ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(colors),
        cmap=cmap, norm=Normalize(*display["log10_limits"], clip=False),
        shading="flat", rasterized=True, linewidth=0)
    for j in range(len(data["L"])):
        changes = np.diff(np.r_[False, data["near_optimal_mask"][:, j], False].astype(np.int8))
        for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            ax.add_patch(Rectangle((x_edges[j], y_edges[a]),
                x_edges[j+1]-x_edges[j], y_edges[b]-y_edges[a],
                facecolor=(1., 1., 1., .12), edgecolor=(1., 1., 1., .75),
                hatch="////", linewidth=0., zorder=3))
    # Distinguish evaluated but insufficiently resolved cells from exact zeros.
    # The scientific arrays and the optimum calculation remain unchanged.
    unresolved = ~data.get("valid", np.ones_like(data["E"], dtype=bool))
    for j in range(len(data["L"])):
        changes = np.diff(np.r_[False, unresolved[:, j], False].astype(np.int8))
        for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            ax.add_patch(Rectangle((x_edges[j], y_edges[a]),
                x_edges[j+1]-x_edges[j], y_edges[b]-y_edges[a],
                facecolor=(.3, .3, .3, .12), edgecolor=".4", hatch="....",
                linewidth=0., zorder=4))
    line, = ax.step(data["L"], data["alpha_star"], where="mid", color="white", lw=.85, zorder=5)
    line.set_path_effects([patheffects.Stroke(linewidth=1.65, foreground="#151515"), patheffects.Normal()])
    ax.set_xscale("log", base=2)
    ax.set(xlim=(x_edges[0], x_edges[-1]), ylim=alpha_bounds, xlabel=r"$L$", ylabel=r"$\alpha$")
    ax.set_xticks([1, 2**6, 2**12, 2**18], [r"$2^0$", r"$2^6$", r"$2^{12}$", r"$2^{18}$"])
    ticks = np.linspace(*alpha_bounds, 7)
    ax.set_yticks(ticks, [f"${x:g}$" for x in ticks])
    ax.minorticks_off()
    ax.tick_params(length=2.5, width=.55, pad=2.)
    ax.xaxis.labelpad, ax.yaxis.labelpad = 1.5, 2.
    assert len(fig.axes) == 1 and ax.get_legend() is None and not ax.get_title()
    fig.savefig(path, dpi=400)
    fig.savefig(path.with_suffix(".png"), dpi=400)
    plt.close(fig)


def describe(data):
    alpha, exact = data["alpha"], data["exact_minimizer_mask"]
    zero = bool(np.all(data["E"] == 0.))
    ai, _ = np.where(exact)
    star = data["alpha_star"]
    finite = np.isfinite(star)
    nominal = np.where(exact.sum(axis=0) == 1, alpha[np.argmax(exact, axis=0)], np.nan)
    adjacent = np.isfinite(nominal[:-1]) & np.isfinite(nominal[1:])
    transitions = adjacent & (nominal[1:] != nominal[:-1])
    credible = np.isfinite(star[:-1]) & np.isfinite(star[1:])
    return dict(exact_zero=zero, nominal_alpha_range=[float(alpha[ai].min()), float(alpha[ai].max())],
        resolved_alpha_range=[float(star[finite].min()), float(star[finite].max())] if finite.any() else None,
        resolved_unique_widths=int(finite.sum()), total_widths=len(star),
        exact_tie_widths=int((exact.sum(axis=0) > 1).sum()),
        uncertainty_unresolved_widths=int(((exact.sum(axis=0) == 1)
            & (data["unresolved_candidate_mask"].sum(axis=0) > 1)).sum()),
        nominal_alpha_changes=int(transitions.sum()),
        resolved_alpha_changes=int((credible & (star[:-1] != star[1:])).sum()),
        minimum_error_first_last=data["minimum_error"][[0, -1]].tolist())


def optimum_label(summary):
    if summary["exact_zero"]:
        return r"all $\alpha$ tied"
    limits = summary["resolved_alpha_range"]
    if limits is None:
        return "optimum unresolved"
    lo, hi = limits
    value = f"{lo:.4g}" if lo == hi else f"[{lo:.4g},{hi:.4g}]"
    relation = "=" if lo == hi else r"\in"
    text = r"$\alpha^\star"+relation+value+"$"
    if summary["resolved_unique_widths"] < summary["total_widths"]:
        text += r"$^{\dagger}$"
    return text


def display_for(bank):
    logs = [np.log10(d["E"][d["E"] > 0.]) for d in bank.values()]
    positive = np.concatenate(logs)
    if not positive.size:
        return dict(colormap="viridis", log10_limits=[-1., 0.], clip=False,
            zero_color="#e8e8e8", all_six_exact_zero=True, scale_defined=False)
    lower, upper = float(np.floor(positive.min())), float(np.ceil(positive.max()))
    if lower == upper:
        lower, upper = lower-.5, upper+.5
    return dict(colormap="viridis", log10_limits=[lower, upper], clip=False,
        zero_color="#e8e8e8", all_six_exact_zero=False, scale_defined=True,
        actual_positive_log_range=[float(positive.min()), float(positive.max())],
        clipped_positive_pixels=0)


def shared_scale(output, observable, display):
    path = output/f"scale_{observable}.tex"
    if display["all_six_exact_zero"]:
        path.write_text(r"{\small All six correlators vanish exactly: $E=0$, so $\log_{10}E$ is undefined. Gray denotes exact zero.}"+"\n", encoding="utf-8")
        return
    gradient = plt.get_cmap("viridis")(np.linspace(0, 1, 2048))[None, :, :]
    plt.imsave(output/"panels"/f"gradient_{observable}.png", np.repeat(gradient, 24, axis=0))
    lines = [r"\begingroup\begin{minipage}{0.8\linewidth}\centering",
        r"\includegraphics[width=\linewidth,height=2mm]{panels/gradient_"+observable+r".png}\par",
        r"\setlength{\unitlength}{0.01\linewidth}\begin{picture}(100,4)"]
    for position, tick in zip(np.linspace(0, 100, 6), np.linspace(*display["log10_limits"], 6)):
        lines.append(r"\put("+f"{position:g}"+r",1){\makebox(0,0){\scriptsize$"+f"{tick:.4g}"+r"$}}")
    lines += [r"\end{picture}\par\vspace{1mm}",
        r"{\small$\log_{10}E^{"+LABELS[observable]+r"}_{X,\eta}$}\end{minipage}\endgroup"]
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")


def figure_tex(observable, summaries, display, alpha):
    lines = [r"\begin{figure}[p]\centering"]
    for ri in range(1, 4):
        for presentation in ("W", "C"):
            desc = summaries[presentation+f"_R{ri}"]
            lines += [r"\begin{subfigure}[t]{0.48\textwidth}\centering",
                r"\includegraphics[width=\linewidth]{panels/"+f"{observable}_{presentation}_R{ri}.pdf"+"}",
                r"\caption{$\mathrm "+presentation+f"$, $R^{ri}$: "+optimum_label(desc)+".}",
                r"\label{fig:current-alpha-"+observable+f"-{presentation}-{ri}"+r"}\end{subfigure}"]
            if presentation == "W":
                lines.append(r"\hfill")
        if ri < 3:
            lines.append(r"\par\medskip")
    lines += [r"\par\medskip\input{scale_"+observable+".tex}"]
    if observable.startswith("TJ"):
        metric = r"$E=[\frac1{64}\sum_s|(z_s-w_s)^3\mu_s|^2]^{1/2}$; the continuum target is zero, so this is an absolute dimensionless RMS, not a relative error."
    elif observable == "TT":
        metric = r"$E=[\frac1{64}\sum_s|\frac{10}{9}(z_s-w_s)^4\mu_s-1|^2]^{1/2}$."
    else:
        metric = r"$E=[\frac1{64}\sum_s|\frac23(z_s-w_s)^2\mu_s-1|^2]^{1/2}$."
    caption = r"$\langle "+LABELS[observable]+r"\rangle$ for direct $\mathrm W=SU(2)_3$ and coset $\mathrm C=SU(6)_1/SU(3)_2$. "+metric
    caption += (r" The same 64 saved ordered unit-disk pairs, shared-frequency law, $p_-=0.01$, $p_+=1000$, "
        +str(len(alpha))+r" alpha nodes in $["+f"{alpha[0]:g},{alpha[-1]:g}"+r"]$ and 301 integer widths $L\in[1,2^{18}]$ are used. The fixed TT-selected epsilons are $0.0206692503922$, $0.0206496645453$, $0.0198029578588$, respectively; none is retuned.")
    if display["all_six_exact_zero"]:
        caption += r" Every sampled alpha is tied at every width; no optimality curve or finite logarithmic scale is assigned."
    else:
        caption += r" White solid curves show numerically resolved unique sampled minimizers; light hatching marks $E\le1.05\min_\alpha E$. Subcaption intervals give the range of resolved alpha optima, not a claim that every intervening value minimizes the error. A dagger marks a case with unresolved widths, where the white curve is omitted. One full-range viridis log scale serves all six panels, without clipping."
    lines += [r"\caption{"+caption+"}", r"\label{fig:current-alpha-"+observable+r"}\end{figure}\clearpage"]
    return "\n".join(lines)+"\n"


def preamble():
    return r"""\documentclass[a4paper,11pt]{article}
\usepackage{jheppub}
\usepackage{subcaption,booktabs,longtable}
\captionsetup{font=small}
\renewcommand{\floatpagefraction}{.45}
\begin{document}
"""


def numerical_tables(output, results, alpha_bounds=None):
    """Write actual alpha values separately from the text-free plot graphics."""
    lines = [r"\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrrrr}\toprule",
        r"Channel & W/R1 & W/R2 & W/R3 & C/R1 & C/R2 & C/R3 \\\midrule"]
    for observable, record in results.items():
        cells = []
        for presentation in ("W", "C"):
            for ri in (1, 2, 3):
                desc = record["panels"][presentation+f"_R{ri}"]
                limits = desc["resolved_alpha_range"]
                if desc["exact_zero"]:
                    value = r"\mathrm{all}"
                elif limits is None:
                    value = r"\mathrm{unresolved}"
                else:
                    lo, hi = limits
                    value = f"{lo:.4g}" if lo == hi else f"[{lo:.4g},{hi:.4g}]"
                    if desc["uncertainty_unresolved_widths"]:
                        value += r"^{\dagger}"
                cells.append("$"+value+"$")
        lines.append("$"+LABELS[observable]+"$ & "+" & ".join(cells)+r" \\")
    lines += [r"\bottomrule\end{tabular}",
        r"\caption{Ranges of numerically resolved sampled alpha optima across the existing 301 widths. A single number denotes a constant resolved optimum; an interval contains the observed values and need not consist entirely of minimizers. A dagger marks a case with additional widths where nearby optima are unresolved by the saved numerical sensitivity. `All' denotes an exact-zero correlator: every alpha is tied. These are fixed TT-selected regulator parameters, not a new epsilon search.}\end{table}",
        r"\clearpage",
        r"\begin{longtable}{lllrrrrr}\caption{Alpha values at five actual saved widths. Braces indicate the numerical candidate set when a unique optimum is unresolved; they are not an interpolated range.}\\",
        r"\toprule Channel & X & R & $1$ & $16$ & $256$ & $4096$ & $262144$ \\\midrule\endfirsthead",
        r"\toprule Channel & X & R & $1$ & $16$ & $256$ & $4096$ & $262144$ \\\midrule\endhead"]
    for observable in results:
        if observable in ("TJ1", "TJ2"):
            continue
        bank, _ = load_family(observable, alpha_bounds)
        for presentation in ("W", "C"):
            for ri in (1, 2, 3):
                data = bank[presentation, ri]
                cells = []
                for width in (1, 16, 256, 4096, 262144):
                    j = int(np.flatnonzero(data["L"] == width)[0])
                    star = data["alpha_star"][j]
                    if np.isfinite(star):
                        text = f"{star:.4g}"
                    else:
                        candidates = data["alpha"][data["unresolved_candidate_mask"][:, j]]
                        text = (r"\{"+",".join(f"{x:.3g}" for x in candidates)+r"\}"
                                if len(candidates) <= 3 else r"\mathrm{unresolved}")
                    cells.append("$"+text+"$")
                lines.append("$"+LABELS[observable]+f"$ & {presentation} & {ri} & "+" & ".join(cells)+r" \\")
    lines += [r"\bottomrule\end{longtable}",
        r"The omitted $TJ^1,TJ^2$ rows are exactly zero in both presentations for every regulator and every width. Every sampled alpha is tied."]
    fragment = "\n".join(lines)+"\n"
    (output/"alpha_summary.tex").write_text(fragment, encoding="utf-8")
    (output/"alpha_values.tex").write_text(preamble()+fragment+r"\end{document}"+"\n", encoding="utf-8")
    compile_tex(output, "alpha_values", preview=False)


def compile_tex(output, stem, preview=True):
    latex = Path.home()/"AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe"
    for _ in range(2):
        result = subprocess.run([str(latex), "--disable-installer", "-interaction=nonstopmode",
            "-halt-on-error", stem+".tex"], cwd=output, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=60)
        (output/(stem+".compiler.log")).write_text(result.stdout, encoding="utf-8")
        if result.returncode:
            raise RuntimeError("Figure compilation failed: "+stem)
    if preview:
        subprocess.run([shutil.which("pdftoppm"), "-scale-to", "2200", "-png", str(output/(stem+".pdf")),
            str(output/(stem+"_preview"))], check=True, capture_output=True, timeout=60)


def install_tt_style(output, progress, alpha_bounds=None):
    """Update only the existing TT graphics and their presentation caption."""
    draft = ROOT.parents[2]/"WZW-project-notes/draft.tex"
    original_bytes = draft.read_bytes()
    original = original_bytes.decode("utf-8").replace("\r\n", "\n")
    updated = original.replace("Solid curves mark unique sampled minimizers", "Solid white curves mark unique sampled minimizers", 1)
    old_clip = "    Colors saturate above $E=10^{12}$; saved errors\n    and optimality calculations are not clipped."
    new_clip = "    One common viridis scale displays the full\n    positive-error range across all six panels\n    without color clipping."
    if old_clip not in updated and new_clip not in updated:
        raise ValueError("The live TT caption changed; inspect before applying the style patch")
    updated = updated.replace(old_clip, new_clip, 1)
    if alpha_bounds is not None:
        # Only change the grid description in this one TT caption.
        caption_start = updated.index("    Relative RMS error of the finite-width $TT$")
        caption_end = updated.index(r"\label{fig:fw_tt_alpha_width}", caption_start)
        caption = updated[caption_start:caption_end]
        old_grid = "    The evaluated grid has $301$ spectral exponents\n    in $[-5,5]$ and $301$ distinct integer widths"
        data = load_family("TT", alpha_bounds)[0]["W", 1]
        new_grid = ("    The evaluated grid has $"+str(len(data["alpha"]))+"$ spectral exponents\n"
            +"    in $["+f"{alpha_bounds[0]:g},{alpha_bounds[1]:g}"+"]$ and $301$ distinct integer widths")
        if old_grid not in caption and new_grid not in caption:
            raise ValueError("The live TT grid description changed; inspect before patching")
        updated = updated[:caption_start]+caption.replace(old_grid, new_grid, 1)+updated[caption_end:]
    for ri in (1, 2, 3):
        old = r"\caption{Direct presentation $\mathrm W$, regulator $R^"+str(ri)+r"$.}"
        new = r"\caption{Direct $\mathrm W$, $R^"+str(ri)+r"$: $\alpha^\star=7/15$.}"
        updated = updated.replace(old, new, 1)
        old = r"\caption{Coset presentation $\mathrm C$, regulator $R^"+str(ri)+r"$.}"
        interval = r"[2/5,1/2]" if ri == 3 else r"[13/30,1/2]"
        new = r"\caption{Coset $\mathrm C$, $R^"+str(ri)+r"$: $\alpha^\star\in"+interval+"$.}"
        updated = updated.replace(old, new, 1)
    baseline = output/"draft.before_white_unclipped.tex"
    if not baseline.exists():
        baseline.write_bytes(original_bytes)
    diff = "".join(difflib.unified_diff(original.splitlines(True), updated.splitlines(True), fromfile="a/draft.tex", tofile="b/draft.tex"))
    if diff:
        (output/"manuscript_tt_style.patch").write_text(diff, encoding="utf-8")
    destination = draft.parent/"figures/finite_width"
    previous = output/"prior_manuscript_TT_assets"
    previous.mkdir(exist_ok=True)
    names = []
    with progress.task("Install white unclipped TT manuscript figure", total=15, unit="files") as task:
        for ri in (1, 2, 3):
            for x in ("W", "C"):
                for ext in ("pdf", "png"):
                    name = f"tt_{x}_R{ri}.{ext}"
                    if not (previous/name).exists():
                        shutil.copy2(destination/name, previous/name)
                    shutil.copy2(output/"panels"/f"TT_{x}_R{ri}.{ext}", destination/name)
                    names.append(name)
                    task.advance()
        for name in ("tt_heatmap_gradient.png", "tt_heatmap_scale.tex"):
            if not (previous/name).exists():
                shutil.copy2(destination/name, previous/name)
        shutil.copy2(output/"panels/gradient_TT.png", destination/"tt_heatmap_gradient.png")
        task.advance()
        scale = (output/"scale_TT.tex").read_text().replace("panels/gradient_TT.png", "figures/finite_width/tt_heatmap_gradient.png")
        (destination/"tt_heatmap_scale.tex").write_text(scale, encoding="utf-8")
        task.advance()
        if draft.read_bytes() != original_bytes:
            raise RuntimeError("Live draft changed during installation; source patch not applied")
        newline = "\r\n" if b"\r\n" in original_bytes else "\n"
        draft.write_bytes(updated.replace("\n", newline).encode("utf-8"))
        task.advance()
    display = json.loads((output/"results.json").read_text())["TT"]["display"]
    json_write(output/"manuscript_installation.json", dict(draft=str(draft), backup=str(baseline),
        prior_assets=str(previous), panel_files=names, numerical_arrays_unchanged=True,
        new_JJ_TJ_figures_inserted_in_draft=False, alpha_bounds=alpha_bounds,
        full_global_TT_log_scale=display["log10_limits"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--observables", nargs="+", choices=list(LABELS), default=[*OBSERVABLES, "TT"])
    parser.add_argument("--reuse-panels", action="store_true", help="Recompile captions/tables using existing unchanged panel graphics")
    parser.add_argument("--install-tt", action="store_true", help="Install the restyled TT panels and update only their manuscript caption")
    parser.add_argument("--alpha-range", type=float, nargs=2, metavar=("MIN", "MAX"),
        help="Restrict to existing evaluated alpha nodes; recompute minima and the common color range")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.alpha_range is not None:
        if not np.isfinite(args.alpha_range).all() or args.alpha_range[0] >= args.alpha_range[1]:
            parser.error("--alpha-range requires two finite increasing endpoints")
        if output == OUTPUT.resolve():
            parser.error("Use --output for a restricted-range edition to preserve the full-range figures")
    (output/"panels").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT.parents[2]/"WZW-project-notes/jheppub.sty", output/"jheppub.sty")
    started = time.perf_counter()
    results, csv_rows, atlas = {}, [], []
    with progress_run("Unclipped JJ/TJ/TT publication atlas", "Viridis, white optima and LaTeX numerical labels; global scale per six panels") as progress:
        with progress.task("Render complete six-panel observable families", total=len(args.observables), unit="families") as task:
            for observable in args.observables:
                bank, sources = load_family(observable, args.alpha_range)
                display = display_for(bank)
                summaries = {}
                for (presentation, ri), data in bank.items():
                    summaries[presentation+f"_R{ri}"] = describe(data)
                    panel_path = output/"panels"/f"{observable}_{presentation}_R{ri}.pdf"
                    if args.reuse_panels:
                        if not panel_path.exists():
                            raise FileNotFoundError(panel_path)
                    else:
                        if args.alpha_range is None:
                            panel(data, panel_path, display=display, curve_color="white")
                        else:
                            windowed_panel(data, panel_path, display, args.alpha_range)
                    for j, width in enumerate(data["L"]):
                        exact = data["alpha"][data["exact_minimizer_mask"][:, j]]
                        possible = data["alpha"][data["unresolved_candidate_mask"][:, j]]
                        near = data["alpha"][data["near_optimal_mask"][:, j]]
                        label = "all-grid-values" if len(exact) == len(data["alpha"]) else ";".join(f"{x:.17g}" for x in exact)
                        star = data["alpha_star"][j]
                        csv_rows.append([observable, presentation, f"R{ri}", int(width), label,
                            float(star) if np.isfinite(star) else "", len(possible),
                            float(possible.min()), float(possible.max()), float(data["minimum_error"][j]),
                            float(near.min()), float(near.max()), len(near)])
                shared_scale(output, observable, display)
                fragment = figure_tex(observable, summaries, display, bank["W", 1]["alpha"])
                (output/f"figure_{observable}.tex").write_text(preamble()+fragment+r"\end{document}"+"\n", encoding="utf-8")
                compile_tex(output, "figure_"+observable)
                atlas.append(fragment)
                results[observable] = dict(display=display, panels=summaries, sources=sources,
                    alpha=bank["W", 1]["alpha"].tolist(), L=bank["W", 1]["L"].tolist(),
                    source_sha256={key: hashlib.sha256(Path(path).read_bytes()).hexdigest() for key, path in sources.items()})
                # Save each completed family before moving to the next.
                json_write(output/"results.json", results)
                task.advance()
        with gzip.open(output/"alpha_optima.csv.gz", "wt", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["observable", "presentation", "regulator", "L", "nominal_minimizer_set",
                "resolved_alpha_star", "candidate_count", "candidate_alpha_min", "candidate_alpha_max",
                "minimum_RMS_error", "near_alpha_min", "near_alpha_max", "near_alpha_count"])
            writer.writerows(csv_rows)
        (output/"atlas.tex").write_text(preamble()+"\n".join(atlas)+r"\end{document}"+"\n", encoding="utf-8")
        with progress.task("Assemble the complete figure atlas", total=1, unit="documents") as task:
            compile_tex(output, "atlas", preview=False)
            numerical_tables(output, results, args.alpha_range)
            task.advance()
        rows = ["<!doctype html><meta charset='utf-8'><title>Current alpha optima</title>",
            "<style>body{font:16px system-ui;max-width:1100px;margin:2em auto}img{width:100%}article{margin:2em 0}</style>",
            "<h1>JJ, TJ and TT: alpha optima</h1><p>Shared-frequency W/C, fixed TT-selected epsilons. "
            "White optima; one unclipped global viridis scale per six-panel figure.</p>",
            "<p><a href='atlas.pdf'>Complete PDF atlas</a> | <a href='alpha_values.pdf'>Numerical alpha tables</a> | <a href='alpha_optima.csv.gz'>Optimal-alpha data</a></p>"]
        for observable in args.observables:
            rows.append(f"<article><h2>{html.escape(observable)}</h2><a href='figure_{observable}.pdf'>PDF</a>"
                        f"<img src='figure_{observable}_preview-1.png' alt='{observable} six-panel figure'></article>")
        (output/"gallery.html").write_text("\n".join(rows), encoding="utf-8")
        if args.install_tt:
            if "TT" not in results:
                raise ValueError("TT must be selected for manuscript installation")
            install_tt_style(output, progress, args.alpha_range)
        (output/"source_at_render.py").write_bytes(Path(__file__).read_bytes())
    json_write(output/"status.json", dict(completed=True, observables=args.observables,
        seconds=time.perf_counter()-started, numerical_integration_performed=False))
    print(json.dumps(dict(output=str(output), seconds=time.perf_counter()-started)))


if __name__ == "__main__":
    main()
