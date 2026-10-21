"""Backend-independent figure composition from saved arrays only.

This module never runs the physical forward model. It preserves saved masks,
integer-width cell geometry and the objective's own per-width optimum. Both
the desktop GUI and command-line exports use this exact renderer.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from grid_tools import cell_edges
from .specification import FigureSpec

STATUS = {1: ("Exact zero", "#fcfcfc"), 2: ("Unresolved cancellation", "#bdbdbd"),
          3: ("Invalid integration", "#efb1c0"), 4: ("Unavailable", "#525252")}


@dataclass
class RenderedFigure:
    figure: Figure
    provenance: dict
    axes: list
    colorbars: list
    notes: list[str]


def heatmap_values(panel, arrays):
    """Return displayed values, scientific statuses and the saved suffix."""
    if panel.realization == "ratio":
        if "log_error_FW_A" in arrays:
            a, b = arrays["log_error_FW_A"], arrays["log_error_FW_B"]
            status = np.maximum(arrays["status_FW_A"], arrays["status_FW_B"]).copy()
            valid = (status == 0) & np.isfinite(a) & np.isfinite(b)
            with np.errstate(invalid="ignore"):
                values = np.where(valid, b-a, np.nan)
            status[~valid & (status < 3)] = 2
            return values, status, None
        a, b = arrays["error_FW_A"], arrays["error_FW_B"]
        valid = ((arrays["status_FW_A"] == 0) & (arrays["status_FW_B"] == 0)
                 & np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0))
        values = np.full(a.shape, np.nan)
        values[valid] = np.log10(b[valid]) - np.log10(a[valid])
        status = np.maximum(arrays["status_FW_A"], arrays["status_FW_B"]).copy()
        status[~valid & (status < 3)] = 2  # A zero/zero ratio is undefined, not exact zero.
        return values, status, None
    suffix = "pair" if panel.realization == "pair" else panel.metric + "_" + panel.realization
    error = arrays["error_" + suffix]
    status = arrays["status_" + suffix].copy()
    if "log_error_"+suffix in arrays and panel.transform == "log10":
        # Squared errors in the expanded alpha tails can exceed float64. Their
        # saved logarithms are finite, valid data, not failed integrations.
        values = arrays["log_error_"+suffix].copy()
        values[status != 0] = np.nan
        return values, status, suffix
    if panel.transform == "linear" and np.any(np.isposinf(error) & (status == 0)):
        raise ValueError("These squared errors exceed the floating-point range. Select log10 colors to use their saved finite logarithms.")
    values = error.copy()
    valid = (status == 0) & np.isfinite(error)
    if panel.transform == "log10":
        valid &= error > 0
        values = np.full(error.shape, np.nan)
        values[valid] = np.log10(error[valid])
    else:
        values[~valid] = np.nan
    status[~np.isfinite(error) & (status == 0)] = 3
    bad_sign = error <= 0 if panel.transform == "log10" else error < 0
    status[bad_sign & (status == 0)] = 2 if panel.transform == "log10" else 3
    return values, status, suffix


def common_limits(items):
    """One actual normalization for every panel using a shared colorbar."""
    first = items[0][0]
    signature = lambda p: ("ratio" if p.realization == "ratio" else
                           ("pair" if p.realization == "pair" else p.metric),
                           "ratio" if p.realization == "ratio" else p.transform,
                           p.cmap, p.colorbar_label, p.vmin, p.vmax)
    if any(signature(panel) != signature(first) for panel, *_ in items):
        raise ValueError("Panels sharing a color group need the same quantity/transform, colormap, "
                         "colorbar label and color limits. Give other panels another group name.")
    valid_values = [values[(status == 0) & np.isfinite(values)] for _, values, status in items]
    valid_values = [values for values in valid_values if values.size]
    low = min(float(values.min()) for values in valid_values) if valid_values else -1.0
    high = max(float(values.max()) for values in valid_values) if valid_values else 1.0
    if first.realization == "ratio" and first.vmin is None and first.vmax is None:
        low, high = -max(abs(low), abs(high), .1), max(abs(low), abs(high), .1)
    if high - low < .5 and first.vmin is None and first.vmax is None:
        low, high = low - .25, high + .25
    low = first.vmin if first.vmin is not None else low
    high = first.vmax if first.vmax is not None else high
    if low >= high:
        raise ValueError("The selected color limits contain no range.")
    return (TwoSlopeNorm(0, low, high) if first.realization == "ratio" and low < 0 < high
            else Normalize(low, high))


def build_figure(spec: FigureSpec, catalogue, progress=None):
    """Build and draw a complete figure; errors leave an existing GUI preview intact."""
    spec.validate()
    style = {"font.family": spec.font_family, "mathtext.fontset": spec.math_font,
             "font.size": spec.font_size, "axes.labelsize": spec.label_size,
             "axes.titlesize": spec.font_size + 1, "xtick.direction": "in", "ytick.direction": "in",
             "xtick.top": False, "ytick.right": False, "axes.linewidth": .7,
             "savefig.facecolor": "white", "text.usetex": False}
    with mpl.rc_context(style):
        fig = Figure(figsize=(spec.width, spec.height), dpi=100, layout="constrained")
        has_header = bool(spec.title or spec.subtitle)
        header_size = .75 if has_header else .01
        footer_size = .7 if spec.show_legend else .01
        body_size = max(1.0, spec.height - header_size - footer_size)
        outer = fig.add_gridspec(3, 1, height_ratios=(header_size, body_size, footer_size))
        header = fig.add_subplot(outer[0]); header.set_axis_off()
        if spec.title:
            header.text(.5, .76 if spec.subtitle else .5, spec.title, ha="center", va="center",
                        fontsize=spec.title_size)
        if spec.subtitle:
            header.text(.5, .18, spec.subtitle, ha="center", va="center", fontsize=spec.font_size)
        body = outer[1].subgridspec(spec.rows, spec.columns)
        footer = fig.add_subplot(outer[2]); footer.set_axis_off()
        prepared, groups, bi_groups = {}, {}, {}
        for i, panel in enumerate(spec.panels):
            optimized=catalogue.entries[panel.dataset].row.get("storage")=="tt-biphase-recipe-v1"
            if optimized and panel.kind=="Distance curve":
                raise ValueError("The matched-epsilon source contains TT finite-width RMS maps. Select Section 4 expanded sweep for distance curves.")
            if optimized and panel.kind!="Bi-heatmap" and panel.metric!="FW":
                raise ValueError("The matched-epsilon source displays finite-width RMS. Select FW as the error objective.")
            if panel.kind=="Bi-heatmap":
                arrays=catalogue.load(panel.dataset)
                if "winner" not in arrays:raise ValueError("Bi-heatmap requires the TT matched-epsilon RMS source")
                values=np.minimum(arrays["log_error_FW_A"],arrays["log_error_FW_B"])
                prepared[i]=(arrays,values)
                group=panel.color_group.strip() or f"__panel_{i}"
                bi_groups.setdefault(group,[]).append((i,panel,values))
                continue
            if panel.kind == "Heatmap":
                arrays = catalogue.load(panel.dataset)
                values, status, suffix = heatmap_values(panel, arrays)
                prepared[i] = (arrays, values, status, suffix)
                group = panel.color_group.strip() or f"__panel_{i}"
                groups.setdefault(group, []).append((i, panel, values, status))
        norms = {group: common_limits([(p, v, s) for _, p, v, s in items])
                 for group, items in groups.items()}
        for group, members in groups.items():
            units = {catalogue.entries[p.dataset].metadata.get("metric_unit", "historical RMS")
                     for _, p, *_ in members}
            if len(units) > 1:
                raise ValueError("Mean-square and historical RMS maps need separate colorbar groups.")
        axes, colorbars, records, notes = [], [], [], []
        legend = {}
        group_axes = {key: [] for key in groups}
        group_meshes = {}
        bi_axes={key:[] for key in bi_groups};bi_norms={};bi_active={}
        for group,members in bi_groups.items():
            first=members[0][1]
            if any((p.cmap,p.cmap_B,p.vmin,p.vmax)!=(first.cmap,first.cmap_B,first.vmin,first.vmax) for _,p,_ in members):
                raise ValueError("Grouped bi-heatmaps need matching A/B colormaps and color limits")
            finite=np.concatenate([v[np.isfinite(v)] for _,_,v in members])
            lo=first.vmin if first.vmin is not None else float(finite.min())
            hi=first.vmax if first.vmax is not None else float(finite.max())
            bi_norms[group]=Normalize(lo,hi if hi>lo else lo+1.)
            bi_active[group]=[model for model in range(2) if any(
                np.any(prepared[i][0]["winner"]==model) for i,_,_ in members)]
        for i, panel in enumerate(spec.panels):
            ax = fig.add_subplot(body[panel.row:panel.row + panel.rowspan,
                                      panel.column:panel.column + panel.colspan])
            axes.append(ax)
            if panel.kind=="Bi-heatmap":
                arrays,values=prepared[i];x=np.log2(arrays["widths"])
                group=panel.color_group.strip() or f"__panel_{i}"
                for model in bi_active[group]:
                    cmap=(panel.cmap,panel.cmap_B)[model]
                    masked=np.ma.array(values,mask=(arrays["winner"]!=model)|~np.isfinite(values))
                    ax.pcolormesh(cell_edges(x),cell_edges(arrays["alpha"]),masked,
                        cmap=cmap,norm=bi_norms[group],shading="flat",rasterized=True)
                ties=np.ma.masked_where(arrays["winner"]!=2,np.zeros_like(values))
                ax.pcolormesh(cell_edges(x),cell_edges(arrays["alpha"]),ties,
                    cmap=ListedColormap(["#bcbcbc"]),shading="flat",rasterized=True)
                if len(bi_active[group])>1 and arrays["ambiguous"].any():
                    ax.contourf(x,arrays["alpha"],arrays["ambiguous"].astype(float),levels=[.5,1.5],
                        colors="none",hatches=["...."])
                if panel.show_zero:ax.axhline(0,color="#777777",ls=":",lw=.7)
                bi_axes[group].append(ax)
                record=catalogue.provenance(panel.dataset)
                record.update(color_limits=[bi_norms[group].vmin,bi_norms[group].vmax],
                    quantity="min of A23 and B23 complex finite-width RMS",A23_colormap=panel.cmap,B23_colormap=panel.cmap_B)
            elif panel.kind == "Distance curve":
                population = catalogue.entries[panel.dataset].row.get("storage") == "section4-population-v2"
                curve = (catalogue.population_curve(panel.dataset, panel.curve_model, panel.curve_alpha, panel.curve_width)
                         if population else catalogue.curve(panel.curve_model, panel.curve_observable, panel.split))
                component = 0 if panel.component == "real" else 1
                project = np.real if component == 0 else np.imag
                values = project(curve["mean"])
                if panel.show_reference:
                    ax.plot(curve["reference_radius"], project(curve["reference"]),
                            color=panel.reference_color, linewidth=panel.line_width,
                            marker="D" if len(curve["reference_radius"]) < 10 else None,
                            markersize=3, label=panel.reference_label)
                    if population:
                        ax.plot(curve["reference_radius"], project(curve["continuum"]),
                                color="#777777", ls=":", lw=panel.line_width,
                                label="Continuum")
                ax.errorbar(curve["radius"], values,
                            yerr=curve["se"][:, component] if panel.show_errorbars else None,
                            fmt="o", color=panel.line_color, markersize=3, capsize=2,
                            linewidth=.8, label=panel.legend_label)
                ax.legend(frameon=False, fontsize=spec.legend_size)
                record = dict(curve["provenance"])
            else:
                arrays = catalogue.load(panel.dataset)
                record = catalogue.provenance(panel.dataset)
                x = np.log2(arrays["widths"])
                suffix = "pair" if panel.realization == "pair" else panel.metric + "_" + panel.realization
                if panel.realization == "ratio" and panel.kind != "Heatmap":
                    raise ValueError("The signed bias ratio is available as a heatmap; use A/B for optimum or width curves.")
                if panel.kind == "Heatmap":
                    arrays, values, status, suffix = prepared[i]
                    group = panel.color_group.strip() or f"__panel_{i}"
                    if panel.cmap not in mpl.colormaps:
                        raise ValueError(f"Unknown matplotlib colormap: {panel.cmap}")
                    mesh = ax.pcolormesh(cell_edges(x), cell_edges(arrays["alpha"]), values,
                                         cmap=mpl.colormaps[panel.cmap], norm=norms[group],
                                         shading="flat", rasterized=True)
                    group_axes[group].append(ax); group_meshes[group] = mesh
                    for code, (label, color) in STATUS.items():
                        if np.any(status == code):
                            mask = np.ma.masked_where(status != code, np.ones_like(values))
                            ax.pcolormesh(cell_edges(x), cell_edges(arrays["alpha"]), mask,
                                          shading="flat", cmap=ListedColormap([color]), rasterized=True)
                            legend.setdefault(label, Patch(facecolor=color, edgecolor="#666", label=label))
                    precision = arrays.get("precision_flag_"+(suffix or "pair"))
                    if precision is not None and precision.any():
                        overlay = ax.contourf(x, arrays["alpha"], precision.astype(float),
                            levels=[.5,1.5], colors="none", hatches=["///"])
                        overlay.set_edgecolor("#c88c1d")
                        overlay.set_linewidth(.35)
                        legend.setdefault("Scaled refinement > 1e-3", Patch(
                            facecolor="none", edgecolor="#c88c1d", hatch="///",
                            label=r"Scaled refinement $>10^{-3}$"))
                        record["refinement_sensitive_cells"] = int(precision.sum())
                    if suffix:
                        near = arrays["near_optimal_" + suffix]
                        if panel.show_band and near.any() and not near.all():
                            ax.contourf(x, arrays["alpha"], near.astype(float), levels=[.5, 1.5],
                                        colors=["white"], alpha=.19)
                            legend.setdefault(spec.band_label, Patch(facecolor="#ddd", label=spec.band_label))
                        if panel.show_optimum:
                            alpha_star = np.where(arrays["resolved_optimum_" + suffix],
                                                  arrays["alpha_star_" + suffix], np.nan)
                            ax.plot(x, alpha_star, color="white", linewidth=panel.line_width + .65)
                            ax.plot(x, alpha_star, color=panel.line_color, linewidth=panel.line_width)
                            legend.setdefault(panel.legend_label, Line2D([], [], color=panel.line_color,
                                                                         lw=panel.line_width, label=panel.legend_label))
                        record["boundary_limited_widths"] = {
                            "lower": arrays["widths"][arrays["lower_boundary_" + suffix]].tolist(),
                            "upper": arrays["widths"][arrays["upper_boundary_" + suffix]].tolist()}
                    if panel.show_zero:
                        ax.axhline(0, color="#e98b23", ls="--", lw=.9)
                        legend.setdefault(spec.zero_label, Line2D([], [], color="#e98b23", ls="--", label=spec.zero_label))
                    if panel.show_contours:
                        levels = [float(value.strip()) for value in panel.contour_levels.split(",") if value.strip()]
                        finite = values[np.isfinite(values)]
                        levels = sorted(set(value for value in levels if finite.size and finite.min() < value < finite.max()))
                        if levels:
                            contours = ax.contour(x, arrays["alpha"], values, levels=levels,
                                                  colors="#333", linewidths=.45)
                            ax.clabel(contours, fontsize=spec.font_size - 2, fmt=lambda v: f"{v:g}")
                    ax.set_xlim(cell_edges(x)[[0, -1]])
                    ax.set_ylim(cell_edges(arrays["alpha"])[[0, -1]])
                    record.update(color_group=group, color_limits=[norms[group].vmin, norms[group].vmax],
                                  displayed_transform="signed log10 ratio" if panel.realization == "ratio" else panel.transform,
                                  shape=list(values.shape), status_counts={str(c): int(np.sum(status == c)) for c in range(5)})
                elif panel.kind == "Alpha optimum":
                    alpha_star = np.where(arrays["resolved_optimum_" + suffix], arrays["alpha_star_" + suffix], np.nan)
                    ax.plot(x, alpha_star, color=panel.line_color, lw=panel.line_width, label=panel.legend_label)
                    ax.legend(frameon=False, fontsize=spec.legend_size)
                else:
                    ai = int(np.argmin(abs(arrays["alpha"] - panel.alpha_value)))
                    actual = float(arrays["alpha"][ai])
                    displayed, status, _ = heatmap_values(panel, arrays)
                    values = np.where(status[ai] == 0, displayed[ai], np.nan)
                    ax.plot(x, values, color=panel.line_color, lw=panel.line_width, label=panel.legend_label)
                    ax.legend(frameon=False, fontsize=spec.legend_size)
                    record.update(requested_alpha=panel.alpha_value, actual_saved_alpha=actual)
                    notes.append(f"Panel {i+1}: saved alpha={actual:g} (requested {panel.alpha_value:g})")
                # Setting ticks outside the data range expands Matplotlib's
                # limits; the new [4,65536] sweep must not acquire blank strips.
                limits = ax.get_xlim()
                ticks = np.unique(np.r_[x[0], np.arange(np.ceil(x[0]/3)*3, x[-1], 3), x[-1]])
                ax.set_xticks(ticks)
                ax.set_xlim(limits)
            ax.set_xlabel(panel.xlabel); ax.set_ylabel(panel.ylabel)
            ax.set_title(panel.title + ("\n" + panel.subtitle if panel.subtitle else ""), pad=8)
            if panel.square:
                ax.set_box_aspect(1)
            ax.set_yscale(panel.yscale)
            if panel.xmin is not None or panel.xmax is not None:
                ax.set_xlim(left=panel.xmin, right=panel.xmax)
            if panel.ymin is not None or panel.ymax is not None:
                ax.set_ylim(bottom=panel.ymin, top=panel.ymax)
            records.append(record)
            if progress:
                progress()
        for group, members in groups.items():
            colorbar = fig.colorbar(group_meshes[group], ax=group_axes[group], location="right", fraction=.045, pad=.025)
            colorbar.set_label(members[0][1].colorbar_label, fontsize=spec.label_size)
            colorbars.append(colorbar)
        for group,members in bi_groups.items():
            first=members[0][1]
            for model in bi_active[group]:
                label,cmap=(("A23",first.cmap),("B23",first.cmap_B))[model]
                colorbar=fig.colorbar(mpl.cm.ScalarMappable(norm=bi_norms[group],cmap=cmap),
                    ax=bi_axes[group],location="right",fraction=.025,pad=.025)
                colorbar.set_label(label+": "+first.colorbar_label,fontsize=spec.label_size)
                colorbars.append(colorbar)
        if spec.show_legend and legend:
            footer.legend(handles=list(legend.values()), loc="center", ncol=min(spec.legend_columns, len(legend)),
                          frameon=False, fontsize=spec.legend_size)
        FigureCanvasAgg(fig).draw()  # Validate math text and layout before replacing a good preview.
    return RenderedFigure(fig, {"created_utc": datetime.now(timezone.utc).isoformat(),
                               "project": spec.to_dict(), "data_root": str(catalogue.root),
                               "panels": records, "notes": notes,
                               "method": "Saved arrays or explicitly export-generated CPU arrays; no alpha interpolation"},
                          axes, colorbars, notes)


def export_figure(rendered, path, dpi=400, overwrite=False):
    """Save one chosen format plus a complete reproducibility sidecar."""
    path = Path(path).resolve()
    suffix = path.suffix.lower().lstrip(".")
    if suffix not in ("png", "pdf", "svg", "jpg", "jpeg", "tif", "tiff"):
        raise ValueError("Choose PNG, PDF, SVG, JPEG or TIFF.")
    sidecar = path.with_suffix(path.suffix + ".figure.json")
    if not overwrite and (path.exists() or sidecar.exists()):
        raise FileExistsError("Output or sidecar exists; choose another name or explicitly allow overwrite.")
    width, height = rendered.figure.get_size_inches()
    if not 36 <= dpi <= 2400 or width * height * dpi**2 > 100_000_000:
        raise ValueError("Choose 36–2400 DPI and at most 100 million output pixels.")
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered.figure.savefig(path, dpi=dpi, format=suffix, facecolor="white")
    result = {**rendered.provenance, "export": {"file": str(path), "format": suffix, "dpi": dpi,
                                               "size_inches": [float(width), float(height)],
                                               "heat_meshes_rasterized": suffix in ("pdf", "svg")}}
    sidecar.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return path
