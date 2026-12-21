"""Independent tests for Phase 2f: compression by second quantisation and training."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nnwzw.affine import compression as CP
from nnwzw.affine.algebra import SLN

ROOT = Path(__file__).resolve().parents[1]
P2F = ROOT / "level-rank-metric" / "phase2f_charged_training"
T1 = ROOT / "campaigns" / "phase2_test1_common_observable_v1"


@pytest.fixture(scope="module")
def runner():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "p2f", ROOT / "scripts" / "run_phase2f_charged_training.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def task_and_ref(runner):
    side = runner.side_data("su2_3")
    runner.N_REF = 3
    task, blk, _sys, _maps = runner.build_task(side, 6, 6)
    runner.calibrate_primaries(task, blk)
    task.freeze_quotient({l: blk[l].module for l, _ in task.channels}, runner.TAU)
    coeffs, bias = runner.reference_coefficients(task, blk)
    return task, blk, coeffs, bias


# ------------------------------------------------- second quantisation is exact
def test_compression_is_an_isometry(task_and_ref):
    task = task_and_ref[0]
    q = task.ref.hardy_isometry(task.m_minus, task.m_plus)
    assert np.abs(q.T @ q - np.eye(task.m)).max() < 1e-14
    g = torch.Generator().manual_seed(0)
    y = torch.randn(task.ref.dim, task.m, generator=g, dtype=CP.TORCH_DTYPE)
    qr = CP.stiefel(y).numpy()
    assert np.abs(qr.T @ qr - np.eye(task.m)).max() < 1e-12


def test_car_stays_exact_in_the_compressed_fock_space():
    """``[:Q_A:, :Q_B:] = :Q_[A,B]: + S(A,B)`` holds exactly after compression.

    This is the CAR statement in bilinear form; it is a property of the induced
    Fock map, not something fitted.  A full (untruncated) window is used so that
    no basis truncation can mask a violation.
    """
    m, m_minus = 6, 3
    pattern = CP.FockPattern(m, m_minus, m_minus, charge=0)
    rng = np.random.default_rng(0)
    p = np.zeros((m, m))
    p[:m_minus, :m_minus] = np.eye(m_minus)
    for _ in range(3):
        a = torch.tensor(rng.normal(size=(m, m)), dtype=CP.TORCH_DTYPE)
        b = torch.tensor(rng.normal(size=(m, m)), dtype=CP.TORCH_DTYPE)
        oa = pattern.operator(a).to_dense()
        ob = pattern.operator(b).to_dense()
        comm = oa @ ob - ob @ oa
        pred = pattern.operator(a @ b - b @ a).to_dense()
        an, bn = a.numpy(), b.numpy()
        q = np.eye(m) - p
        schwinger = float(np.trace(p @ an @ q @ bn) - np.trace(p @ bn @ q @ an))
        pred = pred + schwinger * torch.eye(pattern.n_states, dtype=CP.TORCH_DTYPE)
        assert float((comm - pred).abs().max()) < 1e-9


def test_block_is_invariant_under_internal_gauge_rotations(task_and_ref, runner):
    task, blk, coeffs, _bias = task_and_ref
    grid = np.array([0.2, 0.4, 0.6])
    ref = runner.reference_curves(coeffs, task.alphas, grid)
    q = torch.tensor(task.ref.hardy_isometry(task.m_minus, task.m_plus),
                     dtype=CP.TORCH_DTYPE)
    res = runner.gauge_null(task, q, ref, grid)
    assert res["projector_deviation"] < 1e-12
    assert res["block_relative_deviation"] < 1e-10


def test_compressed_leading_coefficient_matches_the_reference(task_and_ref):
    """At grade 0 the compression is exact, so the leading term must agree."""
    task, _blk, coeffs, _bias = task_and_ref
    q = torch.tensor(task.ref.hardy_isometry(task.m_minus, task.m_plus),
                     dtype=CP.TORCH_DTYPE)
    got = task.coefficients(q)
    for label in coeffs:
        assert np.allclose(got[label].detach().numpy()[0], coeffs[label][0], atol=1e-8)


def test_affine_relations_are_measured_not_assumed(task_and_ref, runner):
    task = task_and_ref[0]
    q = torch.tensor(task.ref.hardy_isometry(task.m_minus, task.m_plus),
                     dtype=CP.TORCH_DTYPE)
    viol = runner.affine_violation(task, q)
    assert viol["isometry_residual"] < 1e-12
    assert viol["structure_relative_residual"] >= 0.0
    assert np.isfinite(viol["central_relative_residual"])


# --------------------------------------------------------------- protocol
def test_split_is_the_frozen_contiguous_block_protocol(runner):
    protocol = json.loads((T1 / "cross_ratio_protocol.json").read_text())
    assert protocol["selected_before_any_model_evaluation"] is True
    blocks = protocol["contiguous_blocks"]
    assert set(runner.TRAIN_BLOCKS).isdisjoint(runner.HELDOUT_BLOCKS)
    assert set(runner.TRAIN_BLOCKS) | set(runner.HELDOUT_BLOCKS) == set(range(len(blocks)))


def test_training_loss_only_ever_sees_training_nodes(runner):
    """Structural: ``train`` slices the grid by ``idx_train`` before the loss."""
    src = (ROOT / "scripts" / "run_phase2f_charged_training.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "train")
    body = ast.dump(fn)
    assert "idx_train" in body
    assert "xs_train" in body
    loss = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "loss_fn")
    assert "idx_held" not in ast.dump(loss)


def test_no_output_adapter_after_the_block(runner):
    """The only trainable object is Q; nothing linear is fitted after the block."""
    src = (ROOT / "nnwzw" / "affine" / "compression.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("Linear", "lstsq"):
            raise AssertionError("output adapter in compression module")
    cls = next(n for n in ast.walk(tree)
               if isinstance(n, ast.ClassDef) and n.name == "CompressedTask")
    names = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    assert "coefficients" in names and "block" in names


def test_o9_starts_at_the_canonical_truncation_and_lifts_back(task_and_ref, runner):
    task = task_and_ref[0]
    hardy = task.ref.hardy_isometry(task.m_minus, task.m_plus)
    model = runner.O9Network(task.ref.dim, task.m, 8, 0, np.eye(task.ref.dim),
                             init_scale=0.0)
    model.q0 = torch.tensor(
        np.linalg.qr(np.hstack([hardy, np.eye(task.ref.dim)]))[0],
        dtype=CP.TORCH_DTYPE)
    q = model().detach().numpy()
    p_o9 = q[:, :task.m_minus] @ q[:, :task.m_minus].T
    p_h = hardy[:, :task.m_minus] @ hardy[:, :task.m_minus].T
    assert np.abs(p_o9 - p_h).max() < 1e-10


def test_direct_grassmann_control_exists_and_is_separately_parameterised(runner):
    assert hasattr(runner, "DirectGrassmann") and hasattr(runner, "O9Network")
    task_params = runner.DirectGrassmann(12, 4, np.zeros((12, 4)), 0).n_parameters
    assert task_params == 48


def test_model_restoration_reproduces_the_recorded_error(task_and_ref, runner):
    task, _blk, coeffs, _bias = task_and_ref
    grid = np.array([0.15, 0.3, 0.45, 0.6])
    ref = runner.reference_curves(coeffs, task.alphas, grid)
    idx = np.arange(len(grid))
    model = runner.DirectGrassmann(task.ref.dim, task.m,
                                   task.ref.hardy_isometry(task.m_minus, task.m_plus),
                                   0, noise=0.05)
    res = runner.train(task, model, ref, grid, idx, idx, 3, 0.01)
    again = runner.evaluate(task, res["q"], ref, grid, idx, idx)
    assert abs(again[0] - res["train_error"]) < 1e-12


# ------------------------------------------------------- recorded results
@pytest.mark.skipif(not (P2F / "charged_training_verdicts.json").exists(),
                    reason="Phase 2f campaign not run")
def test_recorded_verdicts_are_independent_labels():
    v = json.loads((P2F / "charged_training_verdicts.json").read_text())["verdicts"]
    assert set(v) >= {"charged_direct_grassmann", "charged_o9_parameter_training",
                      "neural_value", "dual_training", "cost"}
    assert v["equation_informed_arm"] == "NOT_RUN"
    assert v["cost"] == "COST_ADVANTAGE_NOT_ESTABLISHED"


@pytest.mark.skipif(not (P2F / "cost_accounting.csv").exists(),
                    reason="Phase 2f campaign not run")
def test_cost_accounting_records_every_declared_resource():
    import csv
    rows = list(csv.DictReader((P2F / "cost_accounting.csv").open()))
    required = {"side", "m", "L_ref", "N", "fock_basis_states", "direct_parameters",
                "o9_parameters", "accessible_tangent_rank", "setup_seconds"}
    assert required <= set(rows[0]), set(rows[0])


@pytest.mark.skipif(not (P2F / "split_manifest.json").exists(),
                    reason="Phase 2f campaign not run")
def test_recorded_split_is_contiguous_and_preregistered():
    d = json.loads((P2F / "split_manifest.json").read_text())
    assert d["random_split_used"] is False
    assert d["fixed_before_any_training"] is True
    assert set(d["train_blocks"]).isdisjoint(d["heldout_blocks"])
