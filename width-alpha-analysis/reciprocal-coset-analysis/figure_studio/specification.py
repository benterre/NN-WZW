"""Portable, editable figure projects independent of Tk and numerical data."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path


@dataclass
class PanelSpec:
    dataset: str = "shared/smooth-ir_uv80_shared/P23_sector_TT_all"
    realization: str = "A"              # A=direct, B=coset, pair, ratio
    metric: str = "CFT"                 # CFT or FW
    kind: str = "Heatmap"               # Heatmap, Alpha optimum, Width curve, Distance curve
    row: int = 0
    column: int = 0
    rowspan: int = 1
    colspan: int = 1
    title: str = r"Direct $SU(2)_3$: $\langle TT\rangle$"
    subtitle: str = r"Shared law; smooth-IR; $p_+=80$"
    xlabel: str = r"Feature width $\log_2 m$"
    ylabel: str = r"Spectral exponent $\alpha$"
    cmap: str = "viridis"
    cmap_B: str = "Oranges"            # Bi-heatmap: coset winner gradient
    color_group: str = "errors"          # Blank gives this panel its own colorbar
    colorbar_label: str = r"$\log_{10} E_{\rm CFT}$"
    transform: str = "log10"             # log10 or linear; ratio is already logarithmic
    vmin: float | None = None
    vmax: float | None = None
    xmin: float | None = None
    xmax: float | None = None
    ymin: float | None = None
    ymax: float | None = None
    square: bool = True
    show_optimum: bool = True
    show_band: bool = True
    show_zero: bool = True
    show_contours: bool = False
    contour_levels: str = "-6,-4,-2,0,2,4" # Display coordinates, e.g. log10(error)
    line_color: str = "#171717"
    reference_color: str = "#d55e00"
    line_width: float = 1.25
    legend_label: str = r"$\alpha_\star(m)$"
    reference_label: str = "Finite expectation"
    alpha_value: float = 0.0             # Saved alpha for Width curve
    yscale: str = "linear"
    curve_model: str = "A23"
    curve_observable: str = "TT"
    component: str = "real"
    split: str = "validation"
    show_errorbars: bool = True
    show_reference: bool = True
    curve_alpha: float = 0.0            # New sweep: actually saved alpha slice
    curve_width: int = 4096             # New sweep: actually saved feature width L


@dataclass
class FigureSpec:
    schema_version: int = 1
    title: str = r"Finite-width comparisons"
    subtitle: str = "Saved numerical data"
    rows: int = 1
    columns: int = 1
    width: float = 6.4
    height: float = 5.6
    font_family: str = "STIXGeneral"
    math_font: str = "cm"
    font_size: float = 10.0
    title_size: float = 15.0
    label_size: float = 11.0
    legend_size: float = 9.0
    show_legend: bool = True
    legend_columns: int = 3
    zero_label: str = r"$\alpha=0$"
    band_label: str = "Within 5% + numerical floor"
    dpi: int = 400
    panels: list[PanelSpec] = field(default_factory=lambda: [PanelSpec()])

    def validate(self):
        if not 1 <= self.rows <= 12 or not 1 <= self.columns <= 12:
            raise ValueError("Use 1–12 layout rows and columns.")
        if not self.panels:
            raise ValueError("Add at least one panel.")
        if not all(math.isfinite(value) and value > 0 for value in
                   (self.width, self.height, self.font_size, self.label_size,
                    self.title_size, self.legend_size)):
            raise ValueError("Figure dimensions and font sizes must be positive finite numbers.")
        if not 36 <= self.dpi <= 2400 or self.width * self.height * self.dpi**2 > 100_000_000:
            raise ValueError("Choose 36–2400 DPI and at most 100 million output pixels.")
        if not 1 <= self.legend_columns <= 8:
            raise ValueError("Legend columns must be between 1 and 8.")
        occupied = set()
        for index, panel in enumerate(self.panels, 1):
            if min(panel.row, panel.column) < 0 or min(panel.rowspan, panel.colspan) < 1:
                raise ValueError(f"Panel {index}: invalid position or span.")
            if panel.row + panel.rowspan > self.rows or panel.column + panel.colspan > self.columns:
                raise ValueError(f"Panel {index} extends beyond the layout; increase rows/columns.")
            cells = {(r, c) for r in range(panel.row, panel.row + panel.rowspan)
                     for c in range(panel.column, panel.column + panel.colspan)}
            if occupied & cells:
                raise ValueError(f"Panel {index} overlaps another panel.")
            occupied |= cells
            for lower, upper, name in ((panel.xmin, panel.xmax, "x"),
                                       (panel.ymin, panel.ymax, "y"),
                                       (panel.vmin, panel.vmax, "color")):
                if any(value is not None and not math.isfinite(value) for value in (lower, upper)):
                    raise ValueError(f"Panel {index}: {name} limits must be finite or blank.")
                if lower is not None and upper is not None and lower >= upper:
                    raise ValueError(f"Panel {index}: lower {name} limit must be smaller.")
            if panel.kind not in ("Heatmap", "Bi-heatmap", "Alpha optimum", "Width curve", "Distance curve"):
                raise ValueError(f"Unsupported plot kind: {panel.kind}")
            if panel.realization not in ("A", "B", "pair", "ratio") or panel.metric not in ("FW", "CFT"):
                raise ValueError(f"Panel {index}: invalid realization or metric.")
            if panel.transform not in ("log10", "linear") or panel.yscale not in ("linear", "log"):
                raise ValueError(f"Panel {index}: invalid scale.")
            if panel.line_width <= 0 or not math.isfinite(panel.alpha_value):
                raise ValueError(f"Panel {index}: invalid line width or alpha.")
            if not math.isfinite(panel.curve_alpha) or panel.curve_width < 1:
                raise ValueError(f"Panel {index}: invalid distance-curve alpha or width.")
        return self

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        self.validate()
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "project" in data:  # An export sidecar is also an editable project.
            data = data["project"]
        if data.get("schema_version") != 1:
            raise ValueError("Unsupported figure project version.")
        data["panels"] = [PanelSpec(**row) for row in data["panels"]]
        return cls(**data).validate()


PRESETS = ("Single panel", "Direct versus coset", "SU(2) and SU(3)",
           "Four models", "Two above, one below", "Distance correlators", "Expanded sweep: direct/coset",
           "TT bi-heatmap: on demand", "TT RMS: A23 on demand")


def preset(name):
    """Useful starting layouts; every property remains editable afterward."""
    a = PanelSpec()
    if name in ("TT bi-heatmap: on demand","TT RMS: A23 on demand"):
        from .tt_biphase import OUTPUT,REGULATORS,MODES
        choices=json.loads((OUTPUT/"epsilon_selection.json").read_text())
        panels=[]
        for r,regulator in enumerate(REGULATORS):
            for c,mode in enumerate(MODES):
                panels.append(replace(a,dataset=f"tt-biphase/{regulator}/{mode}",kind="Heatmap",metric="FW",
                    row=c,column=r,title=regulator+": "+("shared" if mode=="shared" else "independent species"),
                    subtitle=rf"$\epsilon={choices[regulator]['epsilon']:.6g}$; $p_-=0.01$, $p_+=1000$",
                    cmap="Blues",cmap_B="Oranges",colorbar_label=r"$\log_{10} R_{\rm FW}$",
                    xlabel=r"Sampled feature width $\log_2 L$",show_optimum=False,show_band=False))
        return FigureSpec(title=r"$\langle TT\rangle$ finite-width RMS: direct $SU(2)_3$ (A23)",
            subtitle="64 fixed unit-disk pairs; A23 only",
            rows=2,columns=3,width=15.5,height=10.7,panels=panels)
    b = replace(a, realization="B", curve_model="B23", title=r"Coset $SU(6)_1/SU(3)_2$: $\langle TT\rangle$")
    c = replace(a, dataset=a.dataset.replace("P23", "P32"), curve_model="A32",
                title=r"Direct $SU(3)_2$: $\langle TT\rangle$")
    d = replace(c, realization="B", curve_model="B32",
                title=r"Coset $SU(6)_1/SU(2)_3$: $\langle TT\rangle$")
    if name == "Expanded sweep: direct/coset":
        a = replace(a, dataset="section4-expanded/b03/TT",
                    xlabel=r"Feature width $\log_2 L$", legend_label=r"$\alpha_\star(L)$",
                    subtitle=r"symmetric; shared; $p_-=0.01$, $p_+=1000$, $\epsilon_B=0.15$",
                    colorbar_label=r"$\log_{10} M_{\rm CFT}$", line_color="#171717")
        b = replace(a, realization="B", curve_model="B23", column=1,
                    title=r"Coset $SU(6)_1/SU(3)_2$: $\langle TT\rangle$")
        return FigureSpec(title="Expanded Section 4 sweep", columns=2, width=10, height=5.6,
                          subtitle="64 saved disk pairs; ordinary population mean squared error",
                          panels=[a, b])
    if name == "Single panel":
        return FigureSpec()
    if name in ("Direct versus coset", "SU(2) and SU(3)"):
        other = b if name == "Direct versus coset" else c
        return FigureSpec(columns=2, width=10, height=5.6,
                          panels=[a, replace(other, column=1)])
    if name == "Four models":
        return FigureSpec(rows=2, columns=2, width=10, height=9,
                          panels=[a, replace(b, column=1), replace(c, row=1),
                                  replace(d, row=1, column=1)])
    if name == "Two above, one below":
        return FigureSpec(rows=2, columns=2, width=10, height=9,
                          panels=[a, replace(b, column=1), replace(c, row=1, colspan=2, square=False)])
    if name == "Distance correlators":
        panels = [replace(p, kind="Distance curve", color_group="", curve_model=model, subtitle="Conditional MC with finite reference",
                          xlabel=r"Separation $r=|z-w|$", ylabel=r"$\operatorname{Re}\langle TT\rangle$",
                          legend_label="Conditional MC ± SE", row=i // 2, column=i % 2)
                  for i, (p, model) in enumerate(zip((a, b, c, d), ("A23", "B23", "A32", "B32")))]
        return FigureSpec(title="Finite-width stress correlators",
                          subtitle=r"$m=4096$, $\alpha=0$, shared law; smooth-IR; UV20",
                          rows=2, columns=2, width=10, height=8, panels=panels)
    raise ValueError(f"Unknown preset: {name}")
