"""Independent CPU checks of the CAR readout and O9 geometry; no relay access."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
import torch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("independent_o9_subject", HERE / "train_o9.py")
SUBJECT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUBJECT)
torch.set_num_threads(1)


def complex_probes(seed=11059, count=25):
    rng = np.random.default_rng(seed)
    return (.1 + .8 * rng.random(count)) * np.exp(2j * np.pi * rng.random(count))


def test_covariance_orientation_and_loss_with_complex_probes():
    w = complex_probes()
    q = SUBJECT.features(w, 8)
    c = SUBJECT.covariance(w, 8)
    manual = sum(np.outer(a, a.conj()) for a in q) / len(q)
    np.testing.assert_allclose(c, manual, atol=1e-15)
    assert np.linalg.norm(c - c.conj()) > .01  # Complex probes expose transposes.
    p = SUBJECT.O9(8, 2, 5, 71)().detach().numpy()
    direct = np.mean([1 - np.vdot(a, p @ a).real for a in q])
    torch_loss = SUBJECT.objective(torch.tensor(p), torch.tensor(c)).item()
    assert abs(direct - torch_loss) < 1e-14


@pytest.mark.parametrize("direct", [False, True])
def test_torch_initialization_preserves_frozen_o9(direct):
    net = SUBJECT.O9(24, 4, 12, 2026091501, direct=direct)
    old = SUBJECT.frozen.FeatureNetwork(24, 4, 12, 2026091501)
    np.testing.assert_allclose(net.b_matrix().detach().numpy(), old.b_matrix(), atol=2e-14)
    np.testing.assert_allclose(net().detach().numpy(), old.projector(), atol=2e-13)


@pytest.mark.parametrize("direct", [False, True])
def test_autograd_against_independent_numpy_finite_difference(direct):
    net = SUBJECT.O9(8, 2, 5, 71, direct=direct)
    c = SUBJECT.covariance(complex_probes(), 8)
    SUBJECT.objective(net(), torch.tensor(c)).backward()
    parameter = net.coordinates if direct else net.b2
    indices = np.random.default_rng(3).choice(parameter.numel(), 12, replace=False)
    flat = parameter.view(-1)
    eps = 1e-6
    for index in indices:
        original = flat[index].item()
        with torch.no_grad():
            flat[index] = original + eps
        plus = np.trace((np.eye(8) - SUBJECT.numpy_projector(
            net.b_matrix().detach().numpy())) @ c).real
        with torch.no_grad():
            flat[index] = original - eps
        minus = np.trace((np.eye(8) - SUBJECT.numpy_projector(
            net.b_matrix().detach().numpy())) @ c).real
        with torch.no_grad():
            flat[index] = original
        assert abs((plus - minus) / (2 * eps) - parameter.grad.reshape(-1)[index].item()) < 2e-8


def test_radial_reflection_and_missing_kernel_bound():
    w = complex_probes()
    p = SUBJECT.O9(8, 2, 5, 71)().detach().numpy()
    raw = w[:, None] ** np.arange(8)
    h = (1 / w.conj())[:, None] ** (-np.arange(1, 9))
    k = raw.conj() @ p @ raw.T
    np.testing.assert_allclose(h @ p @ raw.T, w.conj()[:, None] * k, atol=1e-14)
    result = SUBJECT.physical_metrics(p, w)
    assert result["max_kernel_bound_violation"] < 1e-13
    assert result["kernel_RMS"] <= result["missing_norm_mean"] + 1e-13


def test_wick_determinant_against_jordan_wigner_operators():
    rng = np.random.default_rng(1703)
    n = 3
    z = np.diag([1., -1.])
    annihilator = np.array([[0., 1.], [0., 0.]])
    operators = []
    for k in range(n):
        op = np.array([[1.]])
        for j in range(n):
            op = np.kron(op, z if j < k else annihilator if j == k else np.eye(2))
        operators.append(op)
    left_coefficients = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
    right_coefficients = rng.normal(size=(2, n)) + 1j * rng.normal(size=(2, n))
    left = [sum(v * c for v, c in zip(row, operators)) for row in left_coefficients]
    right = [sum(v * c.conj().T for v, c in zip(row, operators)) for row in right_coefficients]
    vacuum = np.eye(2**n)[:, 0]
    direct = vacuum @ left[0] @ left[1] @ right[1] @ right[0] @ vacuum
    determinant = np.linalg.det(left_coefficients @ right_coefficients.T)
    assert abs(direct - determinant) < 1e-12


def test_oracle_gap_bound_for_independent_random_subspaces():
    rng = np.random.default_rng(123)
    c = SUBJECT.covariance(complex_probes(), 8)
    values, vectors = scipy.linalg.eigh(c)
    reference = vectors[:, -2:] @ vectors[:, -2:].conj().T
    gap = values[-2] - values[-3]
    for _ in range(40):
        q, _ = scipy.linalg.qr(rng.normal(size=(8, 2)) + 1j * rng.normal(size=(8, 2)), mode="economic")
        p = q @ q.conj().T
        excess = np.trace((reference - p) @ c).real
        assert excess + 1e-13 >= gap * np.linalg.norm(p - reference)**2 / 2
        result = SUBJECT.recovery(p, c, 2)
        assert abs(result["gap_bound_rhs"] - gap * np.linalg.norm(p - reference)**2 / 2) < 1e-13


def test_full_angular_law_is_diagonal_and_hardy_optimal():
    radii = np.linspace(.1, .9, 161)
    phases = np.exp(2j * np.pi * np.arange(32) / 32)
    probes = (radii[:, None] * phases).ravel()
    c = SUBJECT.covariance(probes, 24)
    np.testing.assert_allclose(c, np.diag(np.diag(c)), atol=5e-16)
    assert np.all(np.diff(np.diag(c).real) < 0)
    ideal, _, _, _ = SUBJECT.oracle(c, 4)
    np.testing.assert_allclose(ideal, np.diag([1.] * 4 + [0.] * 20), atol=3e-13)
    # Subsampling flattened angular entries changes this law: retain radius rows.
    wrong = SUBJECT.covariance(probes[::16], 24)
    assert np.linalg.norm(wrong - np.diag(np.diag(wrong))) > .1
    retained = probes.reshape(-1, 32)[::8].ravel()
    correct = SUBJECT.covariance(retained, 24)
    np.testing.assert_allclose(correct, np.diag(np.diag(correct)), atol=5e-16)


def test_original_grid_and_midpoints_have_disjoint_complete_fold_partitions():
    handoff = HERE.parents[1] / "phase2b/source/campaigns/phase2_test1_common_observable_v1/TEST2_HANDOFF.json"
    data = json.loads(handoff.read_text(encoding="utf-8"))
    x = np.array(data["cross_ratio_grid"])
    mid = .1025 + .005 * np.arange(160)
    masks = []
    midpoint_masks = []
    for index, (lo, hi) in enumerate(data["contiguous_blocks"]):
        test = (x >= lo) & ((x < hi) if index < 4 else (x <= hi))
        masks.append(test)
        midpoint_masks.append((mid >= lo) & (mid < hi))
        assert not np.any(test & ~test)
        assert len(x[test]) + len(x[~test]) == 161
    np.testing.assert_array_equal(np.sum(masks, axis=0), np.ones(161))
    np.testing.assert_array_equal(np.sum(midpoint_masks, axis=0), np.ones(160))
    assert [int(a.sum()) for a in masks] == [32, 32, 32, 32, 33]
    assert np.min(abs(mid[:, None] - x[None, :])) > .0024


def test_finite_hardy_tail_is_separate_from_projector_error():
    w = complex_probes()
    L = 24
    a = SUBJECT.features(w, L, normalized=False)
    finite = a.conj() @ a.T
    products = w.conj()[:, None] * w[None, :]
    exact = 1 / (1 - products)
    np.testing.assert_allclose(exact - finite, products**L / (1 - products), atol=2e-15)
    diagonal_relative = np.diag((exact - finite) / exact).real
    # Subtracting O(1) kernels loses tiny tails at floating-point precision.
    np.testing.assert_allclose(diagonal_relative, abs(w)**(2 * L), atol=2e-15)


def test_internal_unitary_rotation_is_an_exact_readout_null():
    rng = np.random.default_rng(442)
    q, _ = scipy.linalg.qr(rng.normal(size=(8, 2)) + 1j * rng.normal(size=(8, 2)), mode="economic")
    u, _ = scipy.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
    a = SUBJECT.features(complex_probes(), 8, normalized=False)
    p = q @ q.conj().T
    moved = (q @ u) @ (q @ u).conj().T
    np.testing.assert_allclose(moved, p, atol=2e-15)
    np.testing.assert_allclose(a.conj() @ moved @ a.T, a.conj() @ p @ a.T, atol=2e-14)


@pytest.mark.parametrize("scale", [0., .01, 1., 8., 30.])
def test_canonical_coordinates_preserve_projector_without_covariance(scale):
    rng = np.random.default_rng(1953)
    b = scale * (rng.normal(size=(20, 4)) + 1j * rng.normal(size=(20, 4)))
    p = SUBJECT.numpy_projector(b)
    short = SUBJECT.canonical_b(p, 4)
    assert np.max(scipy.linalg.svdvals(short)) <= np.pi / 2 + 1e-12
    np.testing.assert_allclose(SUBJECT.numpy_projector(short), p, atol=8e-13)


def test_canonical_coordinates_at_orthogonal_cut_locus():
    p = np.diag([0.] * 4 + [1.] * 4 + [0.] * 16)
    short = SUBJECT.canonical_b(p, 4)
    np.testing.assert_allclose(scipy.linalg.svdvals(short), np.pi / 2, atol=1e-13)
    np.testing.assert_allclose(SUBJECT.numpy_projector(short), p, atol=5e-14)


@pytest.mark.parametrize("direct", [False, True])
def test_rechart_preserves_all_readouts_and_only_changes_coordinates(direct):
    net = SUBJECT.O9(24, 4, 12, 2026091501, direct=direct)
    before = net().detach().numpy()
    if not direct:
        hidden_before = [net.w1.detach().clone(), net.b1.detach().clone(), net.w2.detach().clone()]
    error = SUBJECT.rechart(net)
    assert error < 1e-12
    assert np.max(scipy.linalg.svdvals(net.b_matrix().detach().numpy())) <= np.pi / 2 + 1e-12
    np.testing.assert_allclose(net().detach().numpy(), before, atol=1e-13)
    if not direct:
        for original, current in zip(hidden_before, [net.w1, net.b1, net.w2]):
            assert torch.equal(original, current)



def test_physical_gradient_and_qr_retraction_direction():
    rng = np.random.default_rng(915)
    z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    c = z @ z.conj().T
    c /= np.trace(c).real
    q, _ = scipy.linalg.qr(rng.normal(size=(8, 2)) + 1j * rng.normal(size=(8, 2)), mode="economic")
    tangent = c @ q - q @ (q.conj().T @ c @ q)
    np.testing.assert_allclose(q.conj().T @ tangent, 0, atol=2e-16)
    def loss_at(step):
        moved, _ = scipy.linalg.qr(q + step * tangent, mode="economic")
        return np.trace(c).real - np.trace(moved.conj().T @ c @ moved).real
    eps = 1e-5
    derivative = (loss_at(eps) - loss_at(-eps)) / (2 * eps)
    assert abs(derivative + 2 * np.linalg.norm(tangent)**2) < 2e-10
    assert loss_at(1.) < loss_at(0.)


@pytest.mark.parametrize("direct", [False, True])
def test_actual_geometric_refinement_is_descent_and_lifts_into_network(monkeypatch, direct):
    from contextlib import contextmanager
    from types import SimpleNamespace
    class OfflineTasks:
        @contextmanager
        def task(self, *args, **kwargs):
            yield SimpleNamespace(advance=lambda: None)
    rng = np.random.default_rng(952)
    rotation, _ = scipy.linalg.qr(rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8)))
    eigenvalues = np.array([.34, .25, .15, .10, .07, .04, .03, .02])
    c = (rotation * eigenvalues) @ rotation.conj().T
    actual_qr = np.linalg.qr
    iterates = []
    def observed_qr(a, *args, **kwargs):
        result = actual_qr(a, *args, **kwargs)
        # Frozen network initialization also uses QR: retain only rank-2 iterates.
        if a.shape == (8, 2):
            iterates.append(result[0].copy())
        return result
    monkeypatch.setattr(SUBJECT.np.linalg, "qr", observed_qr)
    options = dict(adam_steps=1, adam_lr=0., lbfgs_blocks=0,
                   grassmann_steps=800, grassmann_lr=1., grassmann_tolerance=1e-11)
    initial = SUBJECT.O9(8, 2, 5, 71, direct=direct)
    returned, info = SUBJECT.fit(c, 8, 2, 5, 71, direct, options, OfflineTasks())
    assert info["geometric_steps"] == len(iterates) > 10
    losses = [np.trace(c).real - np.trace(q.conj().T @ c @ q).real for q in iterates]
    assert max(np.diff(losses)) < 2e-14
    assert losses[-1] < losses[0] - .01
    last_projector = iterates[-1] @ iterates[-1].conj().T
    np.testing.assert_allclose(returned, last_projector, atol=2e-13)
    expected = rotation[:, :2] @ rotation[:, :2].conj().T
    assert np.linalg.norm(returned - expected) < 1e-8
    restored = SUBJECT.O9(8, 2, 5, 71, direct=direct)
    restored.load_state_dict({name: torch.tensor(value, dtype=torch.float64, device="cpu")
                              for name, value in info["parameter_state"].items()})
    np.testing.assert_allclose(restored().detach().numpy(), returned, atol=2e-14)
    if not direct:
        for name in ["w1", "b1", "w2", "latent"]:
            assert torch.equal(getattr(initial, name), getattr(restored, name))
        assert not torch.equal(initial.b2, restored.b2)
    assert info["parameter_only"]["normalized_projector_error"] > .1
