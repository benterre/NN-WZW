"""Source/student training utilities and pseudo-label transport.

CONCRETE PERMUTATIONS, NOT ALIGNMENT CLASSES
--------------------------------------------
Exact tensor quantities are constant on an alignment class, so
``alignment.canonical_class`` is the right key for them.  Learned transport is
different, and getting this wrong is a real defect that a first version of the
confirmation campaign shipped:

    Aut-equivalent permutations have identical exact tensor action up to
    semantic automorphism, but an imperfect learned teacher need not be
    Aut(M)-invariant.

Concretely, if ``sigma in Aut(M_R)`` then ``M_R(sigma pi t) = M_R(pi t)`` for
every triple, so ``pi`` and ``sigma o pi`` are exactly equivalent.  But the
teacher's *prediction* ``hat M_R`` is a learned function of local features, and
Aut(M_R) is a symmetry of the fusion tensor, not of those features.  So
``hat M_R(sigma pi t) != hat M_R(pi t)`` in general, the transported
pseudo-labels differ, and the students differ.

Therefore:
  * CERTIFIED must use ``Theta^sigma`` itself, never its class representative;
  * BLIND_IDENTITY must use the literal identity permutation;
  * every learned cache must be keyed by the concrete pulled-back permutation
    ``sigma_R^-1 pi sigma_L``.

:func:`student_cache_key` is the one supported way to build such a key, and
``tests/level_rank/test_concrete_permutation_semantics.py`` is the regression
guard.
"""
from __future__ import annotations

import numpy as np

from . import alignment as al
from .features import unit_means, unit_representative_variance

RIDGE_ALPHA = 1.0


def student_cache_key(perm_gauged, sigma_left, sigma_right):
    """Concrete pulled-back permutation ``sigma_R^-1 pi sigma_L``.

    Injective on concrete permutations -- deliberately NOT canonicalised into
    ``S_Q / Aut(M_R)``.  See the module docstring.
    """
    return al.compose(al.invert(sigma_right), al.compose(perm_gauged, sigma_left))


def transport_pseudo_labels(teacher_units: dict, perm, triples) -> dict:
    """Pseudo-label for target unit ``t`` is the teacher's value at ``perm(t)``.

    ``perm`` is a concrete permutation; passing a class representative here is
    the defect the module docstring describes.
    """
    return {t: teacher_units[al.act(t, perm)] for t in triples}


# --------------------------------------------------------------------------
# ridge
# --------------------------------------------------------------------------

def ridge_fit(x, y, alpha: float = RIDGE_ALPHA):
    d = np.concatenate([x, np.ones((len(x), 1))], 1)
    penalty = alpha * np.eye(d.shape[1])
    penalty[-1, -1] = 0.0
    return np.linalg.solve(d.T @ d + penalty, d.T @ y)


def ridge_predict(weights, x):
    return np.concatenate([x, np.ones((len(x), 1))], 1) @ weights


# --------------------------------------------------------------------------
# frozen symmetric-triple MLP
# --------------------------------------------------------------------------

def frozen_mlp_config() -> dict:
    """The architecture actually used by the final confirmation campaign.

    Read from the frozen triple-learning module rather than restated here, so
    the canonical config cannot drift from the run it describes.  Note this is
    encoder 24 / head 32 -- an earlier mission prompt sketched 16 / 24, which
    was never the configuration any reported run used.
    """
    import run_level_rank_triple_learning_v1 as frozen  # noqa: PLC0415
    return {
        "encoder_width": frozen.H1_,
        "head_width": frozen.H2_,
        "epochs": frozen.EPOCHS,
        "learning_rate": frozen.LR,
        "optimizer": "Adam",
        "symmetric_triple_map": True,
        "learned_adapter": False,
        "provenance": "scripts/run_level_rank_triple_learning_v1.py",
    }


def fit_mlp(z, y, side, dims, seed, mask_train, mask_val, select_every: int = 25):
    """Frozen symmetric-triple MLP with source-side model selection.

    Parameters are checkpointed on the held-out fraction, scored against
    whatever labels ``y`` holds: exact SOURCE labels for a teacher, transported
    pseudo-labels for a student.  No exact target label ever appears in ``y``,
    so model selection cannot leak the evaluation signal.
    """
    import run_level_rank_triple_learning_v1 as frozen  # noqa: PLC0415

    model = frozen.MLP(dims, seed, symmetric=True)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in model.p.items()}
    z_tr = [x[mask_train] for x in z]
    y_tr = y[mask_train]
    z_va = [x[mask_val] for x in z]
    y_va = y[mask_val]
    best, best_params, best_epoch = float("inf"), {k: v.copy() for k, v in model.p.items()}, 0
    for epoch in range(frozen.EPOCHS):
        e, q, h, out = model.fwd(z_tr, side)
        grads = {k: np.zeros_like(v) for k, v in model.p.items()}
        frozen.back(model, z_tr, side, 2 * (out - y_tr) / len(y_tr), grads, e, q, h)
        for k in model.p:
            m_, v_ = state[k]
            m_ = 0.9 * m_ + 0.1 * grads[k]
            v_ = 0.999 * v_ + 0.001 * grads[k] ** 2
            state[k] = (m_, v_)
            model.p[k] -= frozen.LR * (m_ / (1 - 0.9 ** (epoch + 1))) / (
                np.sqrt(v_ / (1 - 0.999 ** (epoch + 1))) + 1e-8)
        if (epoch + 1) % select_every == 0 and len(y_va):
            _a, _b, _c, out_va = model.fwd(z_va, side)
            score = float(np.mean(np.abs(out_va - y_va)))
            if score < best:
                best = score
                best_params = {k: v.copy() for k, v in model.p.items()}
                best_epoch = epoch + 1
    model.p = best_params
    return model, {"selected_epoch": best_epoch, "selection_mae": best}


def mlp_unit_predictions(model, z, side, units, keys):
    """Semantic predictions plus the two structural diagnostics: representative
    variance and the permutation-symmetry residual (which the symmetric triple
    map forces to ~0, and which is measured rather than assumed)."""
    _e, _q, _h, pred = model.fwd(z, side)
    _e2, _q2, _h2, swapped = model.fwd([z[1], z[0], z[2]], side)
    return (unit_means(pred, units, keys),
            unit_representative_variance(pred, units, keys),
            float(np.mean(np.abs(pred - swapped))))


def paired_bootstrap(differences, seed: int = 17, n: int = 6000) -> dict:
    d = np.asarray(differences, float)
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(n)])
    return {"mean": float(d.mean()), "n": int(len(d)),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
