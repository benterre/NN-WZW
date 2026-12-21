"""Ingestion of Iftikhar et al., Science 360, 1315 (2018), Data File S1.

DOI 10.1126/science.aan5592.  The supplementary ZIP ships one tab-separated
ASCII table per published figure panel.  Per its Readme: line 1 names each
column, line 2 gives the unit, and line 3 carries extra qualifiers (which
transmission the column belongs to, the fitted Kondo temperature, ...).

Physical reading of the notation, used consistently below:

* the circuit is a metallic island contacted through up to three QPCs with
  transmissions ``tau_1, tau_2, tau_3``;
* ``G_13``  is measured with QPC2 pinched off (``tau_2 = 0``) -- the
  **two-channel** charge-Kondo regime, ``k = 2``;
* ``G_123`` is measured with all three QPCs open -- the **three-channel**
  regime, ``k = 3``;
* ``tau_13`` denotes the symmetric setting ``tau_1 = tau_3``; ``tau_123``
  denotes ``tau_1 = tau_2 = tau_3``.

Nothing here interpolates, smooths or refits a measured value: every emitted
row carries the number as published together with its source file and line.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

DATASET_ID = "iftikhar2018"
DOI = "10.1126/science.aan5592"

#: figure -> (file, panel, kind) for the panels this benchmark consumes
PANELS = {
    "1C": ("DataFig1C.dat", "gate-voltage sweep, 2CK"),
    "1D": ("DataFig1D.dat", "gate-voltage sweep, 3CK"),
    "2A": ("DataFig2A.dat", "G vs T, 2CK"),
    "2B": ("DataFig2B.dat", "G vs T, 3CK"),
    "3": ("DataFig3.dat", "RG flow, Delta G vs T"),
    "4A": ("DataFig4A.dat", "G vs T/T_K scaling, 2CK"),
    "4B": ("DataFig4B.dat", "G vs T/T_K scaling, 3CK"),
    "6": ("DataFig6.dat", "full tau_2 x tau_13 x T grid"),
}


def _read(path: Path):
    rows = list(csv.reader(path.open(), delimiter="\t"))
    names, units = rows[0], rows[1]
    third = rows[2] if len(rows) > 2 else []
    # a third annotation line is present only when it is not itself numeric
    def numeric(r):
        try:
            float(r[0]); return True
        except (ValueError, IndexError):
            return False
    if numeric(third):
        notes, body = [""] * len(names), rows[2:]
    else:
        notes, body = third, rows[3:]
    body = [r for r in body if r and any(c.strip() for c in r)]
    return names, units, notes, body


def _f(x):
    x = (x or "").strip()
    if x in ("", "--", "nan", "NaN"):
        return None
    return float(x)


def _tau_from_note(note: str):
    """Parse ``tau_13=0.985`` / ``tau_123=0.636`` (tolerating the one duplicated
    ``tau_13=tau_13=0.197`` typo present in DataFig2A.dat)."""
    if not note or "=" not in note:
        return None
    return _f(note.split("=")[-1])


def _tk_from_note(note: str):
    """Parse ``T_K=2.9957K``."""
    if not note or not note.startswith("T_K="):
        return None
    return _f(note[4:].rstrip("K"))


def load_g_vs_t(root: Path, panel: str):
    """Panels 2A / 2B: one temperature column then one conductance column per
    transmission setting."""
    fname, _desc = PANELS[panel]
    names, units, notes, body = _read(root / fname)
    k = 2 if panel == "2A" else 3
    series = "G_13" if k == 2 else "G_123"
    out = []
    for li, row in enumerate(body):
        T = _f(row[0])
        for c in range(1, len(names)):
            tau = _tau_from_note(notes[c] if c < len(notes) else "")
            g = _f(row[c]) if c < len(row) else None
            if tau is None or g is None:
                continue
            out.append(dict(
                dataset_id=DATASET_ID, figure=f"Fig{panel[0]}", panel=panel,
                k=k, g_label=series, T_K=T, T_mK=T * 1000.0,
                tau1=tau, tau2=(0.0 if k == 2 else tau), tau3=tau,
                G=g, uncertainty=None, T_kondo_K=None,
                source_file=fname, source_row=li + 4, source_col=c + 1))
    return out


def load_scaling(root: Path, panel: str):
    """Panels 4A / 4B: repeating (T/T_K, G, ErrG) blocks, each block annotated
    with its fitted ``T_K`` and transmission."""
    fname, _desc = PANELS[panel]
    names, units, notes, body = _read(root / fname)
    k = 2 if panel == "4A" else 3
    series = "G_13" if k == 2 else "G_123"
    blocks = []
    c = 1
    while c + 2 < len(names) + 1 and c + 2 <= len(names):
        tk = _tk_from_note(notes[c] if c < len(notes) else "")
        tau = _tau_from_note(notes[c + 1] if c + 1 < len(notes) else "")
        if tau is not None:
            blocks.append((c, tau, tk))
        c += 3
    out = []
    for li, row in enumerate(body):
        T = _f(row[0])
        for (c0, tau, tk) in blocks:
            g = _f(row[c0 + 1]) if c0 + 1 < len(row) else None
            err = _f(row[c0 + 2]) if c0 + 2 < len(row) else None
            if g is None:
                continue
            out.append(dict(
                dataset_id=DATASET_ID, figure="Fig4", panel=panel,
                k=k, g_label=series, T_K=T, T_mK=T * 1000.0,
                tau1=tau, tau2=(0.0 if k == 2 else tau), tau3=tau,
                G=g, uncertainty=err, T_kondo_K=tk,
                source_file=fname, source_row=li + 4, source_col=c0 + 2))
    return out


def load_grid(root: Path):
    """Panel 6: already tidy -- ``tau_2, tau_13, T, G_2, ErrG_2, G_13, ErrG_13``.

    ``tau_2 == 0`` is the two-channel limit; any ``tau_2 > 0`` opens the third
    channel, so ``k`` is read off the measured configuration rather than assumed.
    """
    fname, _desc = PANELS["6"]
    names, units, notes, body = _read(root / fname)
    out = []
    for li, row in enumerate(body):
        tau2, tau13, T = _f(row[0]), _f(row[1]), _f(row[2])
        g2, eg2, g13, eg13 = (_f(row[3]), _f(row[4]), _f(row[5]), _f(row[6]))
        k = 2 if (tau2 or 0.0) == 0.0 else 3
        out.append(dict(
            dataset_id=DATASET_ID, figure="Fig6", panel="6",
            k=k, g_label="G_13", T_K=T, T_mK=T * 1000.0,
            tau1=tau13, tau2=tau2, tau3=tau13,
            G=g13, uncertainty=eg13, T_kondo_K=None,
            G2_aux=g2, G2_aux_uncertainty=eg2,
            source_file=fname, source_row=li + 3, source_col=6))
    return out


def load_all(root: Path):
    rows = []
    for p in ("2A", "2B"):
        rows += load_g_vs_t(root, p)
    for p in ("4A", "4B"):
        rows += load_scaling(root, p)
    rows += load_grid(root)
    for r in rows:
        r.setdefault("G2_aux", None)
        r.setdefault("G2_aux_uncertainty", None)
        r["regime"] = regime(r)
        r["configuration_id"] = configuration_id(r)
    return rows


#: Scientific regime of a device tuning.  This is deliberately separate from the
#: microscopic channel count ``k``: ``k`` says how many QPCs are open, the regime
#: says which fixed point (if any) the tuning actually sits at.
REGIME_2CK = "2CK_SYMMETRIC_FIXEDPOINT_ARM"
REGIME_3CK = "3CK_SYMMETRIC_FIXEDPOINT_ARM"
REGIME_CROSSOVER = "CROSSOVER_ASYMMETRIC"

#: transmissions are published to 3 decimals, so "equal within source precision"
TAU_TOL = 5e-4


def regime(r) -> str:
    """Classify a tuning by fixed-point membership, not by channel count.

    ``tau_2 == 0``            -> the two-channel symmetric arm;
    ``tau_2 == tau_13``       -> the three-channel symmetric arm;
    anything else             -> a point on the 2CK -> 3CK crossover surface.

    The last class is NOT a set of independent realisations of the symmetric 3CK
    fixed point: those tunings are asymmetric and flow along an RG crossover.
    """
    t1, t2 = r["tau1"], r["tau2"]
    if t2 is None or t2 == 0.0:
        return REGIME_2CK
    if abs(t2 - t1) <= TAU_TOL:
        return REGIME_3CK
    return REGIME_CROSSOVER


def configuration_id(r) -> str:
    """A device tuning: channel count plus the transmission setting.

    Grouped splits must never place two measurements of the same tuning on
    opposite sides, so this is the grouping key -- it deliberately ignores
    temperature and which figure the point was published in.
    """
    t2 = r["tau2"] if r["tau2"] is not None else float("nan")
    return f"k{r['k']}_tau13-{r['tau1']:.3f}_tau2-{t2:.3f}"
