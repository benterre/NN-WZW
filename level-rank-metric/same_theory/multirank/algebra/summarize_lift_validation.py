"""Separate fixed-metric fresh validation from the additional fresh probes.

This only summarizes saved exact coefficients; it performs no new fit,
selection, quadrature, network draw, or physics compilation.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    source = HERE / "lift_full_bank_results" / "coefficients.npz"
    arrays = np.load(source)
    width = 8192
    rows = []
    for lift in ("coset", "midpoint", "physical"):
        original = arrays["original_" + lift]
        fresh = arrays["fresh_" + lift]
        assert original.shape[:2] == (4, 13)
        assert fresh.shape[:2] == (4, 16)
        for ai, alpha in enumerate(arrays["alpha"]):
            delta = sum(fresh[:, :, ai, j] / width**j for j in range(1, 5))
            rows.append({
                "lift": lift,
                "alpha": float(alpha),
                "width": width,
                "fresh_original_52_complex_RMS_I104": float(np.linalg.norm(delta[:, :13]) / np.sqrt(104)),
                "fresh_extra_12_complex_RMS_I24": float(np.linalg.norm(delta[:, 13:]) / np.sqrt(24)),
                "fresh_extra_worst_complex_absolute_error": float(np.max(np.abs(delta[:, 13:]))),
                "fresh_combined_64_complex_RMS_I128": float(np.linalg.norm(delta) / np.sqrt(128)),
            })
    result = {
        "source": "lift_full_bank_results/coefficients.npz",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "ordering_source": "lift_full_bank.py uses PATTERNS then EXTRA at all four FRESH positions",
        "fixed_metric": "First thirteen patterns at four fresh positions, original engineering scales, I104/104",
        "extra_constraints": "Final three patterns at four fresh positions; separately reported, no selection or combined-objective change",
        "rows": rows,
    }
    target = HERE / "lift_full_bank_results" / "fresh_fixed_metric.json"
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
