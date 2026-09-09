"""T1 low-temperature exponent audit regressions."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
T1 = ROOT / "campaigns" / "wzw_realdata_benchmark_v1" / "t1" / "t1_results.json"
pytestmark = pytest.mark.skipif(not T1.exists(), reason="T1 not run")


def load():
    return json.loads(T1.read_text())


def test_no_machine_learning_and_no_warm_rows():
    d = load()
    assert d["machine_learning_used"] is False
    assert d["warm_rows_used"] is False
    assert d["temperatures_mK"] == [7.899, 9.464, 12.052]
    assert max(d["temperatures_mK"]) < 18.0


def test_fixed_points_are_independent_theory_values_not_fits():
    d = load()["fixed_points"]
    assert d["G_2CK"] == pytest.approx(2 * math.sin(math.pi / 4) ** 2)
    assert d["G_3CK"] == pytest.approx(2 * math.sin(math.pi / 5) ** 2)
    assert d["G_3CK"] == pytest.approx(0.690983, abs=1e-6)
    assert "not fitted to these measurements" in d["provenance"]
    assert any("Furusaki" in s for s in d["sources"])
    assert any("Yi" in s for s in d["sources"])


def test_no_kondo_temperature_is_used():
    d = load()
    assert d["T_K_used"] is False
    assert "cancels" in d["alpha_is_T_K_free"]
    src = (ROOT / "scripts" / "run_t1_exponent_audit.py").read_text()
    assert "T_kondo" not in src


def test_three_cold_temperatures_per_configuration():
    for c in load()["per_configuration"]:
        assert len(c["G_cold"]) == 3 and len(c["delta_G"]) == 3


def test_3CK_cold_window_is_consistent_with_the_predicted_two_fifths():
    d = load()
    assert d["cold_supports_3CK_alpha_2_5"]
    ctrl = d["control_comparison"]["k3"]
    assert ctrl["affine_lio_alpha_2_5"]["inside_ci95"]
    assert not ctrl["wrong_alpha_1"]["inside_ci95"]
    assert not ctrl["wrong_alpha_4_5"]["inside_ci95"]


def test_2CK_cold_window_excludes_both_candidate_exponents():
    ctrl = load()["control_comparison"]["k2"]
    assert not ctrl["bcft_selection_alpha_1"]["inside_ci95"]
    assert not ctrl["affine_lio_alpha_1_2"]["inside_ci95"]


def test_window_status_follows_the_declared_rule():
    d = load()
    assert d["w1b_window_status"] in ("ASYMPTOTIC_WINDOW_MISMATCH",
                                      "COLD_WINDOW_ALSO_DISAGREES")
    assert (d["w1b_window_status"] == "ASYMPTOTIC_WINDOW_MISMATCH") == \
        d["cold_supports_2CK_alpha_1"]


def test_exponent_drift_between_windows_is_recorded():
    d = load()["alpha_eff_drifts_with_window"]
    assert "0.69" in d["t1_cold_window_alpha_k2"]
    assert "outside the 95% CI" in d["note"]


def test_unstable_three_point_estimator_is_flagged_not_relied_on():
    c = load()["three_point_estimator_caveat"]
    assert c["usable"] is False
    assert "ill-conditioned" in c["reason"]


def test_source_proximity_criterion_is_quoted_from_the_source():
    d = load()["source_proximity_criterion"]
    assert d["value"] == 0.25
    assert "source paper states" in d["note"]
