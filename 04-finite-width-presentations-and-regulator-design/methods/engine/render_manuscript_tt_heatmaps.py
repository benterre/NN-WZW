"""Select compatible TT caches and render the manuscript's six W/C panels.

This is a data-reuse command. It changes no finite-feature model or integrator,
and performs only the small Gaussian-limit regression check missing from the
compressed coset summaries. Per-position correlators are not written to disk.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from wzw_progress import progress_run
from figure_studio.tt_biphase import CAMPAIGN, REGULATORS, configuration, gaussian_bank, sha
from grid_tools import cell_edges
from render_tt_coset_comparison import DIRECT, OUTPUT as COSET, load
from run_tt_gaussian_relative_table import json_write, statistics

OUTPUT = ROOT / "tt_manuscript_heatmaps_20261021_v1"
DRAFT = ROOT.parents[2] / "WZW-project-notes/draft.tex"
EPSILON_SOURCE = ROOT / "tt_gaussian_relative_optimum_20261020/results.json"
DISPLAY = dict(colormap="viridis", log10_limits=[-1., 12.],
    upper_clip_error=1e12, lower_display_error=.1, modifies_saved_errors=False)
# JHEP's text width is .72 of A4 paper width. Each panel is printed at .48
# text width: the font sizes below are therefore already final physical sizes.
PANEL_INCHES = (.48*.72*210/25.4, 1.65)
STYLE = {"font.family": "serif", "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 8., "axes.labelsize": 9.,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": .55,
    "hatch.linewidth": .35, "pdf.fonttype": 42, "ps.fonttype": 42}


def optimal_sets(error, sensitivity, alpha):
    """Keep numerical ties, interval-overlap candidates and 5%-RMS sets apart.

    The sensitivity is the existing deterministic order/arithmetic indicator,
    not a statistical confidence bound. No floor is added to the 5% criterion.
    """
    minimum = error.min(axis=0)
    exact = error == minimum[None, :]
    lower = np.maximum(0., error-sensitivity)
    upper = error+sensitivity
    minimum_lower, minimum_upper = lower.min(axis=0), upper.min(axis=0)
    candidates = lower <= minimum_upper[None, :]
    resolved = (exact.sum(axis=0) == 1) & (candidates.sum(axis=0) == 1)
    # argmin is used only to locate an already certified singleton. It never
    # breaks ties or supplies an arbitrary curve for an unresolved column.
    index = np.argmin(error, axis=0)
    curve = np.where(resolved, alpha[index], np.nan)
    near = error <= 1.05*minimum[None, :]
    near_uncertain = (lower <= 1.05*minimum_upper[None, :]) & (
        upper >= 1.05*minimum_lower[None, :])
    return dict(minimum_error=minimum, exact_minimizer_mask=exact,
        unresolved_candidate_mask=candidates, unique_resolved=resolved,
        alpha_star=curve, near_optimal_mask=near,
        near_threshold_uncertainty_mask=near_uncertain,
        minimum_error_lower=minimum_lower, minimum_error_upper=minimum_upper)


def compare(w, c):
    """Report matched pixels and separately optimized widths independently."""
    ew, ec = w["E"], c["E"]
    uw, uc = w["numerical_sensitivity"], c["numerical_sensitivity"]
    ties = ew == ec
    winner = np.full(ew.shape, 3, np.uint8)
    winner[ties] = 2
    winner[ew+uw < np.maximum(0., ec-uc)] = 0
    winner[ec+uc < np.maximum(0., ew-uw)] = 1
    mw, mc = w["minimum_error"], c["minimum_error"]
    optimized = np.full(mw.shape, 3, np.uint8)
    optimized[mw == mc] = 2
    optimized[w["minimum_error_upper"] < c["minimum_error_lower"]] = 0
    optimized[c["minimum_error_upper"] < w["minimum_error_lower"]] = 1
    names = ("W_smaller", "C_smaller", "cached_value_tie", "unresolved")
    def minimum_ratio(numerator, denominator):
        positive = denominator > 0.
        return float(np.min(numerator[positive]/denominator[positive])) if positive.any() else None
    report = dict(matched_counts={name: int(np.sum(winner == i)) for i, name in enumerate(names)},
        optimized_counts={name: int(np.sum(optimized == i)) for i, name in enumerate(names)},
        minimum_matched_C_over_W=minimum_ratio(ec, ew),
        minimum_optimized_C_over_W=minimum_ratio(mc, mw))
    return winner, optimized, report


def select_data(progress):
    """Verify the bank, epsilon, law and hash compatibility before reuse."""
    saved_epsilon = json.loads(EPSILON_SOURCE.read_text())
    pairs = configuration()[1]["disk_primary"]
    selection_protocol = json.loads(EPSILON_SOURCE.with_name("protocol.json").read_text())
    original_pairs = np.array([[complex(*z) for z in p]
                               for p in selection_protocol["primary_positions"]])
    if len(pairs) != 64 or not np.array_equal(pairs, original_pairs):
        raise ValueError("Not the exact saved 64-pair regulator-selection bank")
    protocols = {"W": json.loads((DIRECT/"protocol.json").read_text()),
                 "C": json.loads((COSET/"protocol.json").read_text())}
    for presentation, protocol in protocols.items():
        recorded = np.array([[complex(*z) for z in p] for p in protocol["positions"]])
        if not np.array_equal(recorded, pairs) or protocol["primary_pairs"] != 64:
            raise ValueError("Cached position bank differs from the required bank")
        if protocol["momentum_bounds"] != [.01, 1000.]:
            raise ValueError("Cached momentum bounds differ")
        for path, expected in protocol["source_sha256"].items():
            if sha(path) != expected:
                raise ValueError("Cached numerical source hash changed: " + path)
    for spec in protocols["C"]["compiled"]:
        if spec["model"] == "B23" and spec["sharing"] == "shared" and sha(spec["path"]) != spec["sha256"]:
            raise ValueError("Coset readout hash changed")
    direct_key = hashlib.sha256(repr(("T", "T")).encode()).hexdigest()
    direct_path = ROOT/"full_rank_compiled_direct_v1/A23/shared"/(direct_key+".pkl")
    if sha(direct_path) != json.loads(direct_path.with_suffix(".json").read_text())["sha256"]:
        raise ValueError("Direct readout hash changed")
    bank, inputs, checks = {}, {}, {}
    with progress.task("Select exact shared-frequency TT aggregates", total=6, unit="panels") as task:
        for ri, regulator in enumerate(REGULATORS, 1):
            for presentation, model, directory in (("W", "A23", DIRECT), ("C", "B23", COSET)):
                data = load(model, regulator)
                epsilon = float(saved_epsilon[regulator]["epsilon_B"])
                if protocols[presentation]["epsilons"][model][regulator] != epsilon:
                    raise ValueError("Cached epsilon differs from the frozen matched choice")
                if not np.array_equal(data["alpha"], protocols[presentation]["alpha"]):
                    raise ValueError("Alpha labels do not describe the cached axis")
                if not np.array_equal(data["widths"], protocols[presentation]["widths"]):
                    raise ValueError("Width labels do not describe the cached axis")
                alpha, widths = data["alpha"], data["widths"]
                if len(alpha) != 301 or len(np.unique(alpha)) != 301 or len(widths) != 301 or len(np.unique(widths)) != 301:
                    raise ValueError("Expected the existing distinct 301 by 301 grid")
                if widths.dtype.kind not in "iu" or min(widths) < 1 or 0. not in alpha:
                    raise ValueError("Width or alpha axis is invalid")
                # W uses the exact position-averaged squared-error polynomial;
                # C already stores log10 of the specified position RMS. Both
                # include complex normalization and all finite-index powers.
                log_error = data["log_relative_rms"][0]
                error = 10.**log_error
                sensitivity = 10.**data["log_numerical_sensitivity"][0]
                sensitivity += 128*np.finfo(float).eps*np.maximum(1., error)
                if error.shape != (301, 301) or not np.isfinite(error).all():
                    raise ArithmeticError("Nonfinite or wrongly shaped error grid")
                result = dict(E=error, numerical_sensitivity=sensitivity,
                    valid=data["valid"][0], alpha=alpha, L=widths,
                    **optimal_sets(error, sensitivity, alpha))
                bank[presentation, ri] = result
                source = directory/f"{model}_{regulator}_summary.npz"
                inputs[presentation+"_R"+str(ri)] = dict(path=str(source), sha256=sha(source),
                    metadata_path=str(directory/"protocol.json"), metadata_sha256=sha(directory/"protocol.json"),
                    cached_model_id=model, cached_mode_index=0, sharing="shared",
                    metric_recovery="sqrt(exact mean squared complex-relative residual polynomial)" if presentation == "W"
                        else "10**cached log10 complex-relative population RMS; not MSE",
                    epsilon_B=epsilon)
                task.advance()
    with progress.task("Check the existing infinite-width TT table", total=3, unit="regulators") as task:
        for ri, regulator in enumerate(REGULATORS, 1):
            values = gaussian_bank(regulator, saved_epsilon[regulator]["epsilon_B"], pairs, order=80)
            reference = .9/(pairs[:, 0]-pairs[:, 1])**4
            current = statistics(values, reference)
            changes = [abs(current[i]["relative_rms"]-saved_epsilon[regulator]["primary"][model]["relative_rms"])
                       for i, model in enumerate(("A23", "B23"))]
            raw_direct = load("A23", regulator)
            direct_intercept = np.sqrt(raw_direct["mse_coefficients"][0, 0])
            intercept_change = float(np.max(abs(direct_intercept-current[0]["relative_rms"])))
            if max(changes+[intercept_change]) > 1e-6:
                raise ArithmeticError("Gaussian table regression outside cached integration accuracy")
            checks["R"+str(ri)] = dict(epsilon_B=saved_epsilon[regulator]["epsilon_B"],
                Gaussian_RMS={x: current[i]["relative_rms"] for i, x in enumerate(("W", "C"))},
                maximum_previous_table_RMS_change=max(changes),
                maximum_cached_direct_c0_RMS_change=intercept_change,
                quadrature_order=80, per_position_arrays_retained=False)
            task.advance()
    axes = bank["W", 1]
    for data in bank.values():
        if not np.array_equal(data["alpha"], axes["alpha"]) or not np.array_equal(data["L"], axes["L"]):
            raise ValueError("The six panels must share the same exact axes")
    return bank, inputs, checks, pairs


def panel(data, path, *, display=None, curve_color="#ffb000"):
    """Axes only: fixed physical box, no titles, names, legends or colorbars."""
    display = DISPLAY if display is None else display
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=PANEL_INCHES)
    fig.subplots_adjust(left=.18, right=.95, bottom=.26, top=.94)
    log_edges = cell_edges(np.log2(data["L"]))
    x_edges, y_edges = 2.**log_edges, cell_edges(data["alpha"])
    positive = data["E"] > 0.
    colors = np.full(data["E"].shape, np.nan)
    colors[positive] = np.log10(data["E"][positive])
    cmap = plt.get_cmap(display["colormap"]).copy()
    cmap.set_bad(display.get("zero_color", "white"))
    ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(colors),
        cmap=cmap, norm=Normalize(*display["log10_limits"], clip=display.get("clip", True)),
        shading="flat", rasterized=True, linewidth=0)
    # Rectangle unions respect the true sampled cells; no contour interpolation
    # creates an unsupported near-optimal boundary between alpha nodes.
    near = data["near_optimal_mask"]
    for j in range(near.shape[1]):
        edges = np.diff(np.r_[False, near[:, j], False].astype(np.int8))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            ax.add_patch(Rectangle((x_edges[j], y_edges[a]), x_edges[j+1]-x_edges[j], y_edges[b]-y_edges[a],
                facecolor=(1., 1., 1., .12), edgecolor=(1., 1., 1., .75),
                hatch="////", linewidth=0., zorder=3))
    line, = ax.step(data["L"], data["alpha_star"], where="mid", color=curve_color, lw=.85, zorder=5)
    line.set_path_effects([patheffects.Stroke(linewidth=1.65, foreground="#151515"), patheffects.Normal()])
    ax.set_xscale("log", base=2)
    ax.set(xlim=(x_edges[0], x_edges[-1]), ylim=(y_edges[0], y_edges[-1]), xlabel=r"$L$", ylabel=r"$\alpha$")
    ax.set_xticks([1, 2**6, 2**12, 2**18], [r"$2^0$", r"$2^6$", r"$2^{12}$", r"$2^{18}$"])
    ax.set_yticks([-5, -2.5, 0, 2.5, 5], [r"$-5$", r"$-2.5$", r"$0$", r"$2.5$", r"$5$"])
    ax.minorticks_off()
    ax.tick_params(length=2.5, width=.55, pad=2.)
    ax.xaxis.labelpad = 1.5
    ax.yaxis.labelpad = 2.
    assert len(fig.axes) == 1 and ax.get_legend() is None and not ax.get_title()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fixed canvas: tight bounding boxes would change panel dimensions.
    fig.savefig(path, dpi=400)
    fig.savefig(path.with_suffix(".png"), dpi=400)
    plt.close(fig)


def write_scale(directory):
    gradient = plt.get_cmap(DISPLAY["colormap"])(np.linspace(0, 1, 2048))[None, :, :]
    plt.imsave(directory/"tt_heatmap_gradient.png", np.repeat(gradient, 24, axis=0))
    lines = [r"% One shared scale. Numeric tick text and label are typeset by LaTeX.",
        r"\begingroup\begin{minipage}{0.8\linewidth}\centering",
        r"\includegraphics[width=\linewidth,height=2mm]{figures/finite_width/tt_heatmap_gradient.png}\par",
        r"\setlength{\unitlength}{0.01\linewidth}", r"\begin{picture}(100,4)"]
    for tick in (-1, 0, 3, 6, 9, 12):
        position = 100*(tick+1)/13
        label = r"\geq12" if tick == 12 else str(tick)
        lines.append(r"\put("+f"{position:.8f}"+r",1){\makebox(0,0){\scriptsize$"+label+r"$}}")
    lines += [r"\end{picture}\par\vspace{1mm}",
        r"{\small$\log_{10} E^{TT}_{X,\eta}$}\end{minipage}\endgroup"]
    (directory/"tt_heatmap_scale.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


def manuscript_patch(output):
    baseline = output/"draft.original.tex"
    if not baseline.exists():
        baseline.write_bytes(DRAFT.read_bytes())
    original_bytes = baseline.read_bytes()
    original = original_bytes.decode("utf-8").replace("\r\n", "\n")
    updated = original.replace(r"\usepackage{graphicx}", r"""\usepackage{graphicx}
\usepackage{subcaption}
\captionsetup{font=small}
\providecommand{\FWheatmappanel}[1]{\includegraphics[width=\linewidth]{#1}}""", 1)
    old_caption = """Tied minima are retained as
    sets.
"""
    new_caption = """Tied minima are retained as
    sets; the numerical-sensitivity checks resolve
    a unique minimizer at every plotted width.
    The evaluated grid has $301$ spectral exponents
    in $[-5,5]$ and $301$ distinct integer widths
    from $1$ to $2^{18}$.
    Colors saturate above $E=10^{12}$; saved errors
    and optimality calculations are not clipped.
"""
    if original.count(old_caption) != 1:
        raise ValueError("Expected unique finite-width caption text")
    updated = updated.replace(old_caption, new_caption, 1)
    old_ranking = r"""For the regulator parameters and sampled widths
considered here, the direct presentation attains
the smaller optimized $TT$ error. Allowing each
presentation to select its own $\alpha$ therefore
does not reverse the observed preference for
$\mathrm W$ in this comparison. This is a result
for the specified stress correlator, insertion
bank, and parameter range, rather than a universal
ordering of the two presentations.
"""
    new_ranking = r"""For each regulator, the direct presentation has the
smaller $TT$ error at all $301\times301$ matched
$(L,\alpha)$ grid points and at all $301$ widths
after separate minimization over $\alpha$.
No reversal, tie, or unresolved comparison is
detected with the saved numerical-sensitivity checks.
The sampled minimizing exponent for $\mathrm W$ is
$\alpha=7/15\simeq0.4667$ throughout these grids.
For $\mathrm C$ it varies between $13/30$ and $1/2$
for $R^1,R^2$, and between $2/5$ and $1/2$ for $R^3$.
These are results for the specified stress correlator,
insertion bank, shared-frequency law and parameter
range, rather than a universal ordering of the two
presentations.
"""
    if original.count(old_ranking) != 1:
        raise ValueError("Expected unique finite-width ranking paragraph")
    updated = updated.replace(old_ranking, new_ranking, 1)
    # An appendix repeats the old Gaussian-table label. A unique alias keeps
    # this new figure's caption pointed at the preceding main-text table.
    updated = updated.replace(r"\label{tab:tt-relative-gaussian}",
        r"\label{tab:tt-relative-gaussian}\label{tab:tt-relative-gaussian-main}", 1)
    section = updated.index(r"\subsection{Finite width analysis and the optimal distribution}")
    start = updated.index(r"\begin{figure}[t]", section)
    end = updated.index(r"\end{figure}", start)+len(r"\end{figure}")
    figure = updated[start:end].replace(r"\ref{tab:tt-relative-gaussian}",
                                      r"\ref{tab:tt-relative-gaussian-main}")
    updated = updated[:start]+figure+updated[end:]
    newline = "\r\n" if b"\r\n" in original_bytes else "\n"
    (output/"draft.patched.tex").write_bytes(updated.replace("\n", newline).encode("utf-8"))
    patch = "".join(difflib.unified_diff(original.splitlines(True), updated.splitlines(True),
        fromfile="a/draft.tex", tofile="b/draft.tex"))
    (output/"manuscript.patch").write_text(patch, encoding="utf-8")
    (output/"figure_six_panels.tex").write_text(figure+"\n", encoding="utf-8")
    return dict(draft_path=str(DRAFT), original_sha256=hashlib.sha256(original_bytes).hexdigest(),
        patched_sha256=sha(output/"draft.patched.tex"), live_draft_edited=False,
        frozen_original_path=str(baseline),
        minimal_preamble_additions=["subcaption", "captionsetup font=small", "FWheatmappanel includegraphics helper"])


def install_manuscript(output, metadata, progress):
    """Install only the fourteen figure assets and the checked minimal edit."""
    patch = metadata["manuscript_patch"]
    current_hash = sha(DRAFT)
    allowed_hashes = {patch["original_sha256"], patch["patched_sha256"]}
    prior_installation = output/"install_manifest.json"
    if prior_installation.exists():
        previous = json.loads(prior_installation.read_text())
        if sha(previous["backup"]) == patch["original_sha256"]:
            allowed_hashes.add(previous["after_sha256"])
    if current_hash not in allowed_hashes:
        raise RuntimeError("Live manuscript changed; refuse to overwrite unrelated edits")
    destination = DRAFT.parent/"figures/finite_width"
    destination.mkdir(parents=True, exist_ok=True)
    source = output/"figures/finite_width"
    names = [f"tt_{x}_R{i}.{ext}" for i in range(1, 4) for x in ("W", "C") for ext in ("pdf", "png")]
    names += ["tt_heatmap_scale.tex", "tt_heatmap_gradient.png"]
    copied = []
    with progress.task("Install checked manuscript panels and minimal patch", total=15, unit="files") as task:
        for name in names:
            target, asset = destination/name, source/name
            if target.exists() and sha(target) != sha(asset):
                prior = output/"prior_manuscript_assets"/(sha(target)+"_"+name)
                prior.parent.mkdir(parents=True, exist_ok=True)
                if not prior.exists():
                    shutil.copy2(target, prior)
            shutil.copy2(asset, target)
            if sha(target) != sha(asset):
                raise IOError("Installed asset hash mismatch")
            copied.append(dict(path=str(target), sha256=sha(target)))
            task.advance()
        backup = DRAFT.with_name("draft.before_tt_heatmaps_20261021_v1.tex")
        if not backup.exists():
            shutil.copy2(output/"draft.original.tex", backup)
        elif sha(backup) != patch["original_sha256"]:
            raise RuntimeError("Existing manuscript backup differs; preserve it and stop")
        DRAFT.write_bytes((output/"draft.patched.tex").read_bytes())
        if sha(DRAFT) != patch["patched_sha256"]:
            raise IOError("Installed manuscript patch hash mismatch")
        task.advance()
    patch["live_draft_edited"] = True
    json_write(output/"install_manifest.json", dict(draft=str(DRAFT), backup=str(backup),
        before_sha256=current_hash, after_sha256=sha(DRAFT), assets=copied,
        patch_sha256=sha(output/"manuscript.patch")))


def preview(output):
    shutil.copy2(DRAFT.with_name("jheppub.sty"), output/"jheppub.sty")
    source = r"""\documentclass[a4paper,11pt]{article}
\usepackage{jheppub}
\usepackage{subcaption}
\captionsetup{font=small}
\providecommand{\FWheatmappanel}[1]{\includegraphics[width=\linewidth]{#1}}
\renewcommand{\floatpagefraction}{.45}
\begin{document}
% Supply the cross-reference anchor for the existing manuscript table only.
% This layout preview does not reproduce or compile the complete manuscript.
\refstepcounter{table}\label{tab:tt-relative-gaussian-main}
\input{figure_six_panels.tex}
\end{document}
"""
    (output/"six_panel_preview.tex").write_text(source, encoding="utf-8")
    latex = Path.home()/"AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe"
    for _ in range(2):
        result = subprocess.run([str(latex), "--disable-installer", "-interaction=nonstopmode",
            "-halt-on-error", "six_panel_preview.tex"], cwd=output, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, timeout=60)
        (output/"six_panel_preview.compiler.log").write_text(result.stdout, encoding="utf-8")
        if result.returncode:
            raise RuntimeError("LaTeX preview failed; see saved compiler log")
    subprocess.run([shutil.which("pdftoppm"), "-scale-to", "2400", "-png",
        str(output/"six_panel_preview.pdf"), str(output/"six_panel_preview")], check=True, timeout=60,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--smoke", action="store_true", help="Render only W/R1 to test the real pipeline")
    parser.add_argument("--install", action="store_true", help="Copy the reviewed assets and apply the minimal live manuscript patch")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    directory = output/"figures/finite_width"
    directory.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with progress_run("Manuscript TT heatmaps", "Reuse six shared-frequency TT grids; exact RMS overlays; LaTeX assembly") as progress:
        bank, inputs, gaussian_checks, pairs = select_data(progress)
        anchor = bank["W", 1]
        metadata = dict(version=1, presentations={"W": "direct bosonic SU(2)_3", "C": "bosonic SU(6)_1/SU(3)_2"},
            law="Existing shared W and shared scalar phase; asymmetric ghosts; unchanged same-parent denominator stress and affine corrections",
            momentum_bounds=[.01, 1000.], alpha=anchor["alpha"].tolist(), L=anchor["L"].tolist(),
            shape=[301, 301], position_count=64, position_source=str(CAMPAIGN/"grids.npz"),
            position_source_sha256=sha(CAMPAIGN/"grids.npz"),
            position_bank_sha256=hashlib.sha256(np.ascontiguousarray(pairs).tobytes()).hexdigest(),
            metric="E=sqrt(mean_s(abs((10/9)*(z_s-w_s)^4*mu_TT-1)^2)); complex fourth power; population relative RMS",
            inputs=inputs, gaussian_checks=gaussian_checks, display=DISPLAY,
            actual_panel_inches=list(PANEL_INCHES), final_axis_label_points=9., final_tick_points=7.5,
            layout="JHEP A4 11pt, .72 paperwidth text; 3 rows x 2 columns; each .48 textwidth",
            sensitivity="Reuse cached order24/40 and arithmetic indicators, plus 128 eps summation guard; deterministic sensitivity, not a CI",
            exact_minimizer_definition="Stored floating-point E equals its column minimum; no arbitrary tie-breaking",
            unique_curve_definition="Exactly one minimizer, with exactly one candidate after E+/-sensitivity overlap test",
            near_definition="E <= 1.05*min_alpha(E), no floor or sensitivity added to this threshold",
            integration_scope="Compatible finite-width aggregates reused; only Gaussian 64-pair regression checks reevaluated, order80",
            source_sha256=sha(Path(__file__)), smoke_only=args.smoke)
        np.savez_compressed(output/"grids.npz", alpha=anchor["alpha"], L=anchor["L"], positions=pairs,
            log2_L_edges=cell_edges(np.log2(anchor["L"])), alpha_edges=cell_edges(anchor["alpha"]))
        summaries, comparisons = {}, {}
        with progress.task("Save RMS grids, optimum sets and W/C comparisons", total=6, unit="panels") as task:
            for (presentation, ri), data in bank.items():
                np.savez_compressed(output/f"tt_{presentation}_R{ri}_data.npz", **data)
                near_rows = np.where(data["near_optimal_mask"])[0]
                summaries[f"{presentation}_R{ri}"] = dict(
                    minimum_error_first_last=data["minimum_error"][[0, -1]].tolist(),
                    resolved_unique_widths=int(data["unique_resolved"].sum()),
                    exact_tie_widths=int(np.sum(data["exact_minimizer_mask"].sum(axis=0) > 1)),
                    unresolved_widths=int(np.sum(data["unresolved_candidate_mask"].sum(axis=0) > 1)),
                    boundary_minimum_widths=int(np.any(data["exact_minimizer_mask"][[0, -1]], axis=0).sum()),
                    alpha_star_range=[float(np.nanmin(data["alpha_star"])), float(np.nanmax(data["alpha_star"]))],
                    near_alpha_range=[float(data["alpha"][near_rows].min()), float(data["alpha"][near_rows].max())],
                    zero_pixels=int(np.sum(data["E"] == 0)), valid_pixels=int(data["valid"].sum()),
                    upper_clipped_pixels=int(np.sum(data["E"] > DISPLAY["upper_clip_error"])),
                    lower_clipped_positive_pixels=int(np.sum((data["E"] > 0) & (data["E"] < DISPLAY["lower_display_error"]))))
                task.advance()
        for ri in range(1, 4):
            winner, optimized, report = compare(bank["W", ri], bank["C", ri])
            comparisons[f"R{ri}"] = report
            np.savez_compressed(output/f"comparison_R{ri}.npz", matched_winner=winner, optimized_winner=optimized)
        cases = [("W", 1)] if args.smoke else list(bank)
        with progress.task("Render fixed-size axes-only publication panels", total=len(cases), unit="panels") as task:
            for presentation, ri in cases:
                panel(bank[presentation, ri], directory/f"tt_{presentation}_R{ri}.pdf")
                task.advance()
        write_scale(directory)
        if not args.smoke:
            with progress.task("Prepare minimal patch and compile six-panel layout", total=1, unit="documents") as task:
                metadata["manuscript_patch"] = manuscript_patch(output)
                preview(output)
                task.advance()
            if args.install:
                install_manuscript(output, metadata, progress)
        json_write(output/"metadata.json", metadata)
        json_write(output/"results.json", dict(panels=summaries, comparisons=comparisons, gaussian_checks=gaussian_checks))
        (output/"source_at_render.py").write_bytes(Path(__file__).read_bytes())
    json_write(output/"status.json", dict(completed=True, smoke_only=args.smoke, seconds=time.perf_counter()-started,
        new_finite_width_integrations=0, earlier_campaigns_preserved=True))
    print(json.dumps(dict(output=str(output), seconds=time.perf_counter()-started, comparisons=comparisons)))


if __name__ == "__main__":
    main()
