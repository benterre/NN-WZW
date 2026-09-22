"""Square, unsmoothed, evaluated-cell plots of finite-width bias.

The heatmap is a vector collection of adjacent, equally coloured grid cells.
Run-length merging does not interpolate data: the 256-colour lookup is exactly
the same lookup as a conventional pcolormesh. All cell values remain in NPZ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import textwrap
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from direct_wzw_progress import progress_run

STATUS = {0: "resolved", 1: "exact zero", 2: "below numerical resolution", 3: "failed integration"}
STATUS_COLORS = {1: "#ffffff", 2: "#bec7cf", 3: "#d72daa"}
OPTIMUM_STATUS = {0: "interior grid minimum", 1: "boundary grid minimum", 2: "flat within tolerance", 3: "numerically unresolved", 4: "no finite candidate", 5: "exact-zero bias: every alpha minimizes"}
WIDTH_TICKS = np.asarray([1, 8, 64, 512, 4096, 32768, 262144])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                     "axes.titleweight": "semibold", "pdf.fonttype": 42,
                     "svg.fonttype": "none", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.facecolor": "white"})


def check_grid(widths, alphas, *arrays, required_q=None):
    widths, alphas = np.asarray(widths), np.asarray(alphas)
    q = len(alphas)
    if required_q is not None and q != required_q:
        raise ValueError(f"expected Q={required_q}, got {q}")
    if len(widths) != q or len(np.unique(widths)) != q or len(np.unique(alphas)) != q:
        raise ValueError("grid must have exactly Q distinct integer widths and Q distinct alphas")
    if np.any(widths <= 0) or np.any(widths != np.floor(widths)) or np.any(np.diff(widths) <= 0):
        raise ValueError("widths must be strictly increasing positive integers")
    if np.any(np.diff(alphas) <= 0) or not np.all(np.isfinite(alphas)) or not np.any(alphas == 0):
        raise ValueError("alphas must be finite, strictly increasing, and include zero")
    for array in arrays:
        if np.shape(array) != (q, q):
            raise ValueError(f"expected array shape {(q, q)}, got {np.shape(array)}")
    return q


def cell_status(error, floor, exact_zero):
    """No numerical clipping; exact algebraic zeros have a separate category."""
    error, floor, exact_zero = np.asarray(error), np.asarray(floor), np.asarray(exact_zero, bool)
    bad = ~np.isfinite(error) | ~np.isfinite(floor) | (error < 0) | (floor < 0)
    if np.any(exact_zero & ((error != 0) | bad)):
        raise ValueError("an exact-zero mask must identify finite zero error")
    status = np.zeros(error.shape, dtype=np.uint8)
    status[(error <= floor) & ~exact_zero] = 2
    status[exact_zero] = 1
    status[bad] = 3
    return status


def optimum_data(alphas, error, floor, exact_zero):
    """Restricted-grid minima and the complete, possibly disconnected band.

    The numerical allowance is the floor at the candidate plus the floor at
    the selected minimum. This symmetric allowance cannot claim a resolved
    distinction between estimates whose numerical intervals overlap.
    """
    status = cell_status(error, floor, exact_zero)
    valid = status != 3
    safe = np.where(valid, error, np.inf)
    indices = np.argmin(safe, axis=0)
    cols = np.arange(error.shape[1])
    minimum = safe[indices, cols]
    local = floor[indices, cols]
    band = valid & (error <= 1.05 * minimum[None, :] + floor + local[None, :])
    optimum_status = np.zeros(error.shape[1], dtype=np.uint8)
    optimum_status[(indices == 0) | (indices == len(alphas)-1)] = 1
    unresolved = (minimum <= local) | ~np.isfinite(minimum)
    optimum_status[unresolved] = 3
    spread = np.max(np.where(valid, error, -np.inf), axis=0)-minimum
    flat = spread <= np.max(np.where(valid, floor, 0), axis=0)+local
    optimum_status[flat] = 2
    optimum_status[np.all(exact_zero, axis=0)] = 5
    optimum_status[~np.any(valid, axis=0)] = 4
    stars = np.asarray(alphas)[indices].astype(float)
    stars[np.isin(optimum_status, [2, 4, 5])] = np.nan
    return {"index": indices, "alpha_star": stars, "minimum": minimum,
            "minimum_floor": local, "near_optimal": band,
            "status": optimum_status, "cell_status": status}


def cell_edges(values):
    values = np.asarray(values, float)
    if len(values) < 2:
        raise ValueError("at least two coordinates are required")
    return np.r_[values[0]-(values[1]-values[0])/2,
                 (values[:-1]+values[1:])/2, values[-1]+(values[-1]-values[-2])/2]


def _runs_vertices(codes, xedges, yedges):
    """Merge only adjacent cells with the identical discrete display colour."""
    vertices, ids = [], []
    for row, line in enumerate(codes):
        changes = np.r_[0, np.flatnonzero(line[1:] != line[:-1])+1, len(line)]
        for left, right in zip(changes[:-1], changes[1:]):
            code = int(line[left])
            if code < 0:
                continue
            vertices.append(((xedges[left], yedges[row]), (xedges[right], yedges[row]),
                             (xedges[right], yedges[row+1]), (xedges[left], yedges[row+1])))
            ids.append(code)
    return np.asarray(vertices, dtype=float).reshape(-1, 4, 2), np.asarray(ids, int)


def vector_cells(ax, widths, alphas, values, cmap, norm, valid=None, alpha=1.):
    """Add a fully vector cell map without coordinate/data interpolation."""
    values = np.asarray(values)
    if valid is None:
        valid = np.isfinite(values)
    colors = cmap(np.arange(cmap.N))
    codes = np.full(values.shape, -1, dtype=int)
    if np.any(valid):
        # This is Matplotlib's finite listed-colour lookup, not data clipping.
        codes[valid] = np.minimum((np.asarray(norm(values[valid])) * cmap.N).astype(int), cmap.N-1)
        codes[valid] = np.maximum(codes[valid], 0)
    verts, indices = _runs_vertices(codes, cell_edges(np.log2(widths)), cell_edges(alphas))
    collection = PolyCollection(verts, facecolors=colors[indices], edgecolors="none",
                                linewidth=0, antialiased=False, alpha=alpha, rasterized=False)
    ax.add_collection(collection)
    return len(verts)


def setup_axes(ax, widths, alphas, *, title, ylabel=True):
    ax.set_box_aspect(1)
    ticks = WIDTH_TICKS[(WIDTH_TICKS >= widths[0]) & (WIDTH_TICKS <= widths[-1])]
    ax.set(xlim=(np.log2(widths[0]), np.log2(widths[-1])), ylim=(alphas[0], alphas[-1]),
           xticks=np.log2(ticks), xticklabels=[f"{x:,}" for x in ticks],
           xlabel="Width per independent pool, m (log scale)",
           ylabel="Spectral exponent, alpha" if ylabel else "", title=title)
    ax.tick_params(axis="x", labelsize=8, rotation=32)
    ax.tick_params(axis="y", labelsize=9)
    ax.axhline(0, color="#ec5746", linestyle="--", linewidth=1, zorder=8)


def _draw_status(ax, widths, alphas, status):
    if not np.any(status):
        return 0
    return vector_cells(ax, widths, alphas, status.astype(float),
                        ListedColormap(["white", STATUS_COLORS[1], STATUS_COLORS[2], STATUS_COLORS[3]]),
                        Normalize(-.5, 3.5), valid=status > 0)


def draw_error_panel(ax, widths, alphas, error, floor, exact_zero, limits, title, *, ylabel=True):
    opt = optimum_data(alphas, error, floor, exact_zero)
    status = opt["cell_status"]
    logs = np.full(error.shape, np.nan)
    logs[status == 0] = np.log10(error[status == 0])
    cmap, norm = plt.get_cmap("viridis", 256), Normalize(*limits)
    rectangles = vector_cells(ax, widths, alphas, logs, cmap, norm, valid=status == 0)
    rectangles += _draw_status(ax, widths, alphas, status)
    setup_axes(ax, widths, alphas, title=title, ylabel=ylabel)
    x = np.log2(widths)
    # Near-optimal cells remain separate when the band has disconnected pieces.
    if np.any(opt["near_optimal"]) and not np.all(opt["near_optimal"]):
        ax.contour(x, alphas, opt["near_optimal"].astype(float), levels=[.5],
                   colors="#ffd877", linewidths=.6, alpha=.9, zorder=5)
    visible_star = np.where(opt["status"] == 3, np.nan, opt["alpha_star"])
    ax.plot(x, visible_star, color="white", linewidth=1.4, zorder=7)
    boundary = opt["status"] == 1
    stride = max(1, len(widths)//18)
    marker = boundary & (np.arange(len(widths)) % stride == 0)
    ax.scatter(x[marker], opt["alpha_star"][marker], marker="^", s=13,
               c="white", edgecolors="#4d4d4d", linewidths=.35, zorder=9, clip_on=False)
    for code, marker, color in [(2, "s", "#424242"), (3, "x", "#ae521c"), (4, "x", "#d72daa")]:
        selected = (opt["status"] == code) & (np.arange(len(widths)) % stride == 0)
        if np.any(selected):
            yy = np.full(np.count_nonzero(selected), alphas[0]+.035*(alphas[-1]-alphas[0]))
            ax.scatter(x[selected], yy, marker=marker, s=12, c=color, linewidths=.8, zorder=9)
    positive = error[status == 0]
    levels = [value for value in [-4., -3., -2.]
              if positive.size and np.min(positive) < 10**value < np.max(positive)]
    if levels:
        cs = ax.contour(x, alphas, np.ma.masked_where(status != 0, logs),
                        levels=levels, colors="white", linestyles=":", linewidths=.8, zorder=6)
        ax.clabel(cs, fmt=lambda v: f"1e{int(v)}", fontsize=7, inline_spacing=2)
    return opt, rectangles, matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)


def theory_title(meta, rep):
    n, k = meta["N"], meta["k"]
    if rep == "A":
        return f"SU({n}) at level {k}\nDirect Wakimoto"
    if k == 1:
        return f"SU({n}) at level 1 / trivial sector\nIdentity parent realization of SU({n}) at level 1"
    return f"SU({n*k}) at level 1 / SU({k}) at level {n}\nParent/coset realization of SU({n}) at level {k}"


def caption(meta, q, law=None):
    law = law or meta.get("law", {})
    regulator = meta.get("regulator_label")
    if regulator is None:
        regulator = ", ".join(f"{dict(ir='p_IR', uv='p_UV', eps='epsilon_p', p0='p0').get(key,key)}={value}" for key, value in law.items())
    parts = [f"{q} x {q} evaluated grid ({q*q:,} alpha/width combinations per panel).",
             meta.get("component_label", meta.get("id", "")) + "; " + meta.get("config_label", ""),
             meta.get("metric_label", ""), meta.get("readout", ""), regulator,
             "Own finite-regulator Gaussian reference; complete inverse-width polynomial; analytic widths."]
    if "Cartan" in meta.get("scope", ""):
        parts.insert(1, "Cartan-sector only.")
    return " ".join(str(part).strip().rstrip(".")+"." for part in parts if part)


def legend_handles(statuses=(), optimum_statuses=()):
    out = [Line2D([], [], color="#ec5746", linestyle="--", label="alpha = 0"),
           Line2D([], [], color="#777777", linewidth=1.5, label="Grid minimum (white on map)"),
           Line2D([], [], color="#caa14c", linewidth=.8, label="5% + local numerical floor"),
           Line2D([], [], color="#777777", linestyle=":", label="Fixed error contours")]
    for code in sorted(set(statuses)-{0}):
        out.append(Patch(facecolor=STATUS_COLORS[code], edgecolor="#888888", label=STATUS[code]))
    for code, mark, label in [(1, "^", "Boundary minimum"), (2, "s", "Flat: no selected alpha"),
                               (3, "x", "Unresolved minimum"), (4, "x", "No finite candidate")]:
        if code in optimum_statuses:
            out.append(Line2D([], [], color="#555555", marker=mark, linestyle="none", markersize=4, label=label))
    return out


def _save(fig, base, dpi):
    # Fixed page dimensions keep the physical square axes exactly square.
    fig.savefig(str(base)+".png", dpi=dpi)
    fig.savefig(str(base)+".pdf", metadata={"Creator": "NN-WZW evaluated width-alpha atlas"})
    renderer = fig.canvas.get_renderer()
    dims = []
    for ax in fig.axes:
        if ax.get_xlabel().startswith("Width per"):
            bbox = ax.get_window_extent(renderer)
            dims.append([float(bbox.width), float(bbox.height)])
    plt.close(fig)
    for width, height in dims:
        if abs(width-height) > 1e-5 * max(width, height):
            raise AssertionError("heatmap plotting area is not physically square")
    return dims


def dominance_data(error_a, error_b, status_a, status_b):
    ratio = np.full(error_a.shape, np.nan)
    ordinary = (status_a == 0) & (status_b == 0)
    ratio[ordinary] = np.log10(error_b[ordinary])-np.log10(error_a[ordinary])
    status = np.zeros(error_a.shape, np.uint8)
    # Distinguish zeros; never use epsilon denominators or assign 0/0 a ratio.
    status[(status_a == 1) & (status_b == 1)] = 1  # both exactly zero
    status[(status_a == 1) & (status_b == 0)] = 2  # direct exactly zero
    status[(status_b == 1) & (status_a == 0)] = 3  # parent exactly zero
    status[((status_a == 2) | (status_b == 2))] = 4
    status[((status_a == 3) | (status_b == 3))] = 5
    return ratio, status


def render_map(data, meta, output, limits, *, dpi=220, law=None, formats=("comparison", "A", "B", "dominance")):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    widths, alphas = np.asarray(data["widths"]), np.asarray(data["alphas"])
    arrays = [data[f"{key}_{rep}"] for rep in "AB" for key in ("error", "error_floor", "exact_zero")]
    q = check_grid(widths, alphas, *arrays)
    errors = {rep: np.asarray(data[f"error_{rep}"]) for rep in "AB"}
    floors = {rep: np.asarray(data[f"error_floor_{rep}"]) for rep in "AB"}
    zeros = {rep: np.asarray(data[f"exact_zero_{rep}"], bool) for rep in "AB"}
    opts = {rep: optimum_data(alphas, errors[rep], floors[rep], zeros[rep]) for rep in "AB"}
    result = {"id": meta["id"], "Q": q, "shape_A": list(errors["A"].shape), "shape_B": list(errors["B"].shape),
              "limits": list(limits), "files": {}, "square_axes_pixels": {}, "vector_rectangles": {},
              "status_counts": {}, "optimum_status_counts": {}}
    for rep in "AB":
        result["status_counts"][rep] = {STATUS[key]: int(np.sum(opts[rep]["cell_status"] == key)) for key in STATUS}
        result["optimum_status_counts"][rep] = {OPTIMUM_STATUS[key]: int(np.sum(opts[rep]["status"] == key)) for key in OPTIMUM_STATUS}
    allstatus = set(np.unique(np.concatenate([opts[r]["cell_status"].ravel() for r in "AB"])))
    alloptstatus = set(np.unique(np.concatenate([opts[r]["status"] for r in "AB"])))
    for layout in [x for x in formats if x in ("comparison", "A", "B")]:
        reps = "AB" if layout == "comparison" else layout
        comparison = len(reps) == 2
        fig = plt.figure(figsize=(14.2, 9.2) if comparison else (7.8, 9.2))
        if comparison:
            rectangles = [[.061, .285, .386, .386*14.2/9.2], [.507, .285, .386, .386*14.2/9.2]]
            colorbox = [.923, .285, .018, .386*14.2/9.2]
        else:
            rectangles = [[.122, .285, .704, .704*7.8/9.2]]
            colorbox = [.859, .285, .030, .704*7.8/9.2]
        for rep, rectangle in zip(reps, rectangles):
            ax = fig.add_axes(rectangle)
            _, count, sm = draw_error_panel(ax, widths, alphas, errors[rep], floors[rep], zeros[rep],
                                            limits, theory_title(meta, rep))
            result["vector_rectangles"][layout+"_"+rep] = count
        fig.colorbar(sm, cax=fig.add_axes(colorbox), label="log10 finite-width bias")
        if meta.get("kind") == "component":
            title = meta.get("family", "") + " | " + meta.get("component_label", "")
        else:
            title = meta.get("family", "") + " | " + ("Selected-bank RMS" if meta.get("kind") == "aggregate" else "Sector RMS")
        fig.suptitle(textwrap.fill(title, 110 if comparison else 62), y=.986, fontsize=12, fontweight="bold")
        fig.legend(handles=legend_handles(allstatus, alloptstatus), loc="lower center",
                   bbox_to_anchor=(.5, .158), ncol=4 if comparison else 2, fontsize=8,
                   frameon=False, columnspacing=1.3, handlelength=2.)
        fig.text(.06, .132, textwrap.fill(caption(meta, q, law), 171 if comparison else 89),
                 ha="left", va="top", fontsize=8.1, linespacing=1.3)
        base = output/(meta["id"]+"_"+layout)
        result["square_axes_pixels"][layout] = _save(fig, base, dpi)
        result["files"][layout] = {ext: base.name+"."+ext for ext in ("png", "pdf")}
    ratio, ds = dominance_data(errors["A"], errors["B"], opts["A"]["cell_status"], opts["B"]["cell_status"])
    if "dominance" in formats:
        fig = plt.figure(figsize=(7.8, 9.2))
        ax = fig.add_axes([.122, .285, .704, .704*7.8/9.2])
        finite = ratio[np.isfinite(ratio)]
        bound = max(1., float(np.ceil(np.max(abs(finite))*2)/2)) if finite.size else 1.
        cmap, norm = plt.get_cmap("coolwarm", 256), Normalize(-bound, bound)
        count = vector_cells(ax, widths, alphas, ratio, cmap, norm)
        colors = ["white", "white", "#851c13", "#153a81", "#bec7cf", "#d72daa"]
        count += vector_cells(ax, widths, alphas, ds, ListedColormap(colors), Normalize(-.5, 5.5), valid=ds > 0)
        parent_name = f"SU({meta['N']*meta['k']})_1 / SU({meta['k']})_{meta['N']}" if meta["k"] > 1 else f"SU({meta['N']})_1 identity parent"
        setup_axes(ax, widths, alphas, title="Equal width: log10(parent / direct bias)\n"+parent_name+f" versus SU({meta['N']})_{meta['k']} direct")
        if finite.size and finite.min() < 0 < finite.max():
            ax.contour(np.log2(widths), alphas, np.ma.masked_invalid(ratio), levels=[0], colors="black", linewidths=.9)
        elif finite.size and np.max(abs(finite)) < 1e-12:
            ax.text(.5, .5, "Equal resolved biases", transform=ax.transAxes, ha="center", fontsize=11,
                    bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none"})
        cax = fig.add_axes([.859, .285, .030, .704*7.8/9.2])
        fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, label="Positive: smaller direct bias")
        dominance_title = f"SU({meta['N']}) at level {meta['k']} | " + (meta.get("component_label", "") if meta.get("kind") == "component" else meta.get("family", "")+" RMS")
        fig.suptitle(textwrap.fill(dominance_title+" | bias dominance", 70),
                     y=.986, fontsize=12, fontweight="bold")
        labels = {1: "Both exact zero: ratio undefined", 2: "Direct exact zero", 3: "Parent exact zero",
                  4: "Numerically unresolved ratio", 5: "Failed integration"}
        handles = [Line2D([], [], color="#ec5746", linestyle="--", label="alpha = 0"),
                   Line2D([], [], color="black", label="Equal bias contour")]
        handles += [Patch(facecolor=colors[i], edgecolor="#888", label=labels[i]) for i in labels if np.any(ds == i)]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .175), ncol=2, fontsize=8, frameon=False)
        fig.text(.06, .132, textwrap.fill(caption(meta, q, law), 89), va="top", fontsize=8.1, linespacing=1.3)
        base = output/(meta["id"]+"_dominance")
        result["square_axes_pixels"]["dominance"] = _save(fig, base, dpi)
        result["files"]["dominance"] = {ext: base.name+"."+ext for ext in ("png", "pdf")}
        result["vector_rectangles"]["dominance"] = count
        result["dominance_limits"] = [-bound, bound]
    result["dominance_status_counts"] = {str(code): int(np.sum(ds == code)) for code in range(6)}
    if "comparison" in result["files"]:
        preview = output/(meta["id"]+"_preview.png")
        with Image.open(output/result["files"]["comparison"]["png"]) as source:
            source.thumbnail((1100, 1100), Image.Resampling.LANCZOS)
            source.save(preview, optimize=True)
        result["preview_file"] = preview.name
        result["preview_bytes"] = int(preview.stat().st_size)
    result["files_bytes"] = {layout: {ext: int((output/name).stat().st_size) for ext, name in names.items()}
                             for layout, names in result["files"].items()}
    result["square_axes_inches"] = {layout: [[w/plt.rcParams["figure.dpi"], h/plt.rcParams["figure.dpi"]]
                                              for w, h in dimensions]
                                     for layout, dimensions in result["square_axes_pixels"].items()}
    analysis = {f"{key}_{rep}": val for rep in "AB" for key, val in opts[rep].items()}
    analysis.update(dominance=ratio, dominance_status=ds, widths=widths, alphas=alphas)
    dest = output.parent/"plot_analysis"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/(meta["id"]+".npz"), **analysis)
    result["analysis_file"] = str(Path("plot_analysis")/(meta["id"]+".npz"))
    return result


def scale_group(meta):
    # Components use complex magnitude; sector RMS has the inherited 1/sqrt(2).
    if "scale_group" in meta:
        return meta["scale_group"]
    group = meta.get("kind", "component")+":"+meta.get("family", "")
    if meta.get("kind") == "aggregate":
        group += ":"+("Cartan-only" if "Cartan" in meta.get("scope", "") else "current-stress")
    return group


def shared_limits(manifest, data_dir):
    result = {}
    for row in manifest["maps"]:
        with np.load(Path(data_dir)/row["data_file"]) as data:
            group = scale_group(row)
            lo, hi = result.get(group, (np.inf, -np.inf))
            for rep in "AB":
                e, f, z = (data[key+"_"+rep] for key in ("error", "error_floor", "exact_zero"))
                s = cell_status(e, f, z)
                values = np.log10(e[s == 0])
                if len(values):
                    lo, hi = min(lo, float(np.min(values))), max(hi, float(np.max(values)))
            result[group] = [lo, hi]
    for group, (lo, hi) in result.items():
        if not np.isfinite(lo):
            result[group] = [-5., 0.]
        else:
            result[group] = [float(np.floor(lo)), max(float(np.floor(lo)+1), float(np.ceil(hi)))]
    return result


def render_worker(row, data_dir, output_dir, limits, dpi, law, formats, q):
    """Worker does not create a progress session; parent observes every result."""
    started = time.perf_counter()
    with np.load(Path(data_dir)/row["data_file"]) as data:
        check_grid(data["widths"], data["alphas"], data["error_A"], data["error_B"], required_q=q)
        entry = render_map(data, row, Path(output_dir)/"figures", limits[scale_group(row)],
                           dpi=dpi, law=law, formats=formats)
    entry["scale_group"] = scale_group(row)
    entry["elapsed_seconds"] = time.perf_counter()-started
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="directory containing manifest.json and map arrays")
    parser.add_argument("--output", type=Path, required=True, help="directory containing figures/ and plots.json")
    parser.add_argument("--map", "--ids", action="append", default=[], help="render only these exact map IDs; repeatable")
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 9), help="CPU plotting processes; progress remains in parent")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--formats", nargs="+", choices=["A", "B", "comparison", "dominance"], default=["A", "B", "comparison", "dominance"])
    args = parser.parse_args()
    started = time.perf_counter()
    manifest_path = args.input/"manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    result_file = args.output/"plots.json"
    old = json.loads(result_file.read_text(encoding="utf-8")) if args.resume and result_file.exists() else {}
    if result_file.exists() and not args.resume:
        raise FileExistsError("output already contains plots.json; use --resume with the unchanged rendering protocol")
    results = old.get("maps", [])
    completed = {row["id"] for row in results}
    selected = [row for row in manifest["maps"] if (not args.map or row["id"] in args.map)]
    if args.map and set(args.map)-{row["id"] for row in selected}:
        raise ValueError("requested map ID not found")
    protocol = {"manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "dpi": args.dpi, "formats": args.formats, "Q": manifest.get("Q")}
    if old and old.get("protocol") != protocol:
        raise ValueError("resume requires identical manifest, source, DPI, formats and grid; use a fresh output directory")
    def checkpoint(running):
        result_file.write_text(json.dumps({"Q": manifest.get("Q"), "maps": sorted(results, key=lambda r:r["id"]),
            "family_limits": limits, "protocol": protocol, "running": running,
            "rendering": "Discrete 256-colour lookup; adjacent identical-colour cells merged for fully vector PDF; no interpolation"},
            indent=2)+"\n", encoding="utf-8")
    with progress_run("WZW width-alpha square figures", "Vector heatmaps from actually evaluated coefficient grids") as run:
        connected = run.wait_connected(timeout=10)
        with run.task("Shared family colour ranges", total=1, unit="catalogues") as task:
            limits = shared_limits(manifest, args.input)
            if old and old.get("family_limits") != limits:
                raise ValueError("shared family limits changed; refused to reuse incompatible panels")
            task.advance()
        remaining = [row for row in selected if row["id"] not in completed]
        representatives = [(4, 2, "EF"), (3, 4, "HEF"), (2, 5, "EFEF"), (5, 2, "connected_HHHH"), (4, 3, "TT"), (2, 4, "TEF")]
        def priority(row):
            for order, (n, k, key) in enumerate(representatives):
                if row["N"] == n and row["k"] == k and row.get("kind") == "component" and row.get("configs") == [0] and row.get("keys", [""])[0].startswith(key):
                    return order
            return len(representatives)
        remaining.sort(key=priority)
        with run.task("Render square map sets", total=len(remaining) or None, unit="maps") as task:
            if args.workers == 1:
                for row in remaining:
                    entry = render_worker(row, args.input, args.output, limits, args.dpi, manifest.get("law"), args.formats, manifest.get("Q"))
                    results.append(entry)
                    checkpoint(True)
                    task.advance()
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as executor:
                    futures = {executor.submit(render_worker, row, args.input, args.output, limits, args.dpi,
                                manifest.get("law"), args.formats, manifest.get("Q")): row["id"] for row in remaining}
                    for future in as_completed(futures):
                        entry = future.result()
                        results.append(entry)
                        checkpoint(True)
                        task.advance()
    checkpoint(False)
    final = json.loads(result_file.read_text(encoding="utf-8"))
    final.update(relay_connected=connected, relay_flush_ok=run.flush_ok,
                 elapsed_seconds=time.perf_counter()-started, workers=args.workers)
    result_file.write_text(json.dumps(final, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
