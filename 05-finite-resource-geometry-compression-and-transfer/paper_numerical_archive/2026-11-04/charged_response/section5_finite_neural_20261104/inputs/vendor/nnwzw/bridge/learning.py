"""Models and metrics for the certified level-rank bridge experiment.

Declared BEFORE any result was inspected:

* **Primary target** is the *unnormalised* exact integer orbit-fusion vector.
  L1 normalisation happens to be injective on all 25 ordered pairs (0
  collisions), but the unnormalised vector carries strictly more information --
  its row sums range over {1,2,3,4,6} -- so it is the primary and the
  normalised vector is reported alongside.
* The targets are **not one-hot** (values in {0,1,2}, up to three nonzero
  components), so this is multi-output regression, never five-class
  classification.
* **Exact-vector accuracy rounding rule**: a prediction counts as exact when
  ``clip(round_half_away_from_zero(y_hat), 0, None)`` equals the integer target
  in all five components.
* **Fusion-support accuracy**: the predicted support ``{c : y_hat_c > 1/2}``
  equals the true support.
"""

from __future__ import annotations

import numpy as np


# --- declared rounding rule ---------------------------------------------------

def round_half_away(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def exact_vector_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    rounded = np.clip(round_half_away(pred), 0, None)
    return float(np.mean(np.all(rounded == target, axis=1)))


def support_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.all((pred > 0.5) == (target > 0.5), axis=1)))


def component_mae(pred, target) -> float:
    return float(np.mean(np.abs(pred - target)))


def relative_l1(pred, target) -> float:
    denominator = np.sum(np.abs(target), axis=1)
    denominator = np.where(denominator == 0, 1.0, denominator)
    return float(np.mean(np.sum(np.abs(pred - target), axis=1) / denominator))


# --- symmetric pair map -------------------------------------------------------

def pair_features(a: np.ndarray, b: np.ndarray, symmetric: bool = True) -> np.ndarray:
    """``p(z1,z2) = [z1+z2, z1*z2, |z1-z2|]`` -- symmetric by construction.

    With ``symmetric=False`` the raw concatenation is used instead; that is the
    ablation for the commutativity control.
    """
    if not symmetric:
        return np.concatenate([a, b], axis=-1)
    return np.concatenate([a + b, a * b, np.abs(a - b)], axis=-1)


# --- ridge --------------------------------------------------------------------

def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float):
    n_features = x.shape[1]
    design = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
    gram = design.T @ design
    penalty = alpha * np.eye(n_features + 1)
    penalty[-1, -1] = 0.0                      # never penalise the intercept
    return np.linalg.solve(gram + penalty, design.T @ y)


def ridge_predict(weights, x):
    design = np.concatenate([x, np.ones((x.shape[0], 1))], axis=1)
    return design @ weights


# --- small MLP (fixed architecture, chosen before the seed sweep) --------------

HIDDEN_ENCODER = 16
HIDDEN_HEAD = 24


class BridgeMLP:
    """Side-specific encoders -> symmetric pair map -> shared head.

    The architecture is fixed before the sweep: encoder ``d -> 16`` (tanh), pair
    map to ``48``, head ``48 -> 24 -> 5`` (tanh then linear).  No search is run
    against any test split.
    """

    def __init__(self, dims: dict[str, int], seed: int, symmetric: bool = True,
                 adapter: str = "none"):
        rng = np.random.default_rng(seed)
        self.symmetric = symmetric
        self.adapter_mode = adapter
        scale = lambda a, b: rng.standard_normal((a, b)) * np.sqrt(2.0 / (a + b))
        self.params: dict[str, np.ndarray] = {}
        for side, d in dims.items():
            self.params[f"W1_{side}"] = scale(d, HIDDEN_ENCODER)
            self.params[f"b1_{side}"] = np.zeros(HIDDEN_ENCODER)
        width = 3 * HIDDEN_ENCODER if symmetric else 2 * HIDDEN_ENCODER
        self.params["W2"] = scale(width, HIDDEN_HEAD)
        self.params["b2"] = np.zeros(HIDDEN_HEAD)
        self.params["W3"] = scale(HIDDEN_HEAD, 5)
        self.params["b3"] = np.zeros(5)
        if adapter == "learned":
            self.params["P"] = np.eye(5) + 0.01 * rng.standard_normal((5, 5))

    def encode(self, x, side):
        return np.tanh(x @ self.params[f"W1_{side}"] + self.params[f"b1_{side}"])

    def forward(self, xa, xb, side):
        za, zb = self.encode(xa, side), self.encode(xb, side)
        p = pair_features(za, zb, self.symmetric)
        h = np.tanh(p @ self.params["W2"] + self.params["b2"])
        return h @ self.params["W3"] + self.params["b3"]

    def parameter_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def forward_flops(self, dims: dict[str, int]) -> int:
        """Multiply-accumulates for one pair, counted per side and summed."""
        total = 0
        for _side, d in dims.items():
            total += 2 * d * HIDDEN_ENCODER          # two primaries encoded
        width = 3 * HIDDEN_ENCODER if self.symmetric else 2 * HIDDEN_ENCODER
        total += width * HIDDEN_HEAD + HIDDEN_HEAD * 5
        return int(total)
