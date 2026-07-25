import torch
import torch.nn as nn

import math, os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import integrate
from scipy.special import jv, expi, exp1  # Bessel J_n
from scipy.optimize import curve_fit
# from numba import njit, int32, prange
# from numba.experimental import jitclass

try:
    import cupy as cp
except ImportError:
    cp = np
    HAS_CUPY = False
else:
    HAS_CUPY = True


plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern"],
    'text.latex.preamble': r'\usepackage{amsmath}\usepackage{amssymb}', # Use sans-serif math font
})



# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Regulators                                                          ║
# ╚══════════════════════════════════════════════════════════════════════╝

EPSILON = 1e-3

class ResBlock(nn.Module):
    def __init__(self, width):
        super().__init__()

        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)

        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)

        self.act = nn.Tanh()

    def forward(self, x):

        y = self.fc1(x)
        y = self.norm1(y)
        y = self.act(y)

        y = self.fc2(y)
        y = self.norm2(y)

        return self.act(x + y)

class CutoffNet(nn.Module):

    def __init__(self,
                width=64,
                depth=6,
                epsilon=1e-3):

        super().__init__()

        self.epsilon = epsilon

        # Input embedding

        self.input = nn.Sequential(
            nn.Linear(1, width),
            nn.LayerNorm(width),
            nn.Tanh()
        )

        # Residual stack

        self.blocks = nn.ModuleList(
            [ResBlock(width) for _ in range(depth)]
        )

        self.output = nn.Linear(width, 1)

    def forward(self, x):

        # log coordinates help enormously when x spans decades

        z = torch.log1p(x)

        h = self.input(z)

        for block in self.blocks:
            h = block(h)

        raw = self.output(h)

        envelope = (
            torch.exp( -x * self.epsilon) # * (1.0 - torch.exp(-x / self.epsilon))
        )

        return torch.abs(raw * envelope)

device = "cuda"

net = CutoffNet(
    width=128,
    depth=1,
    epsilon=EPSILON
).double().to(device)

net.load_state_dict(
    torch.load("cutoff_net.pth", map_location=device)
)

net.eval()

@torch.inference_mode()
def regulator_nn(k_cp):

    # CuPy -> Torch (zero copy)
    x_torch = torch.utils.dlpack.from_dlpack(k_cp[...,None]) # type: ignore

    # add feature dimension if necessary
    if x_torch.ndim == 1:
        x_torch = x_torch[:, None]

    y_torch = net(x_torch)

    # Torch -> CuPy (zero copy)
    y_cp = cp.from_dlpack(y_torch)

    return cp.prod(y_cp.squeeze(-1), axis=1)


def regulator_ben(k_cp):
    return cp.exp(- EPSILON * cp.sum(k_cp, axis=1))

def regulator_pietro(k_cp):
    return cp.prod((1 - cp.exp(- k_cp / EPSILON)) * cp.exp(- EPSILON * k_cp), axis=1)

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  HELPERs                                                             ║
# ╚══════════════════════════════════════════════════════════════════════╝

def _to_numpy(a):
    """Move array to CPU if on GPU."""
    if HAS_CUPY and isinstance(a, cp.ndarray):
        return cp.asnumpy(a) # type: ignore
    return np.asarray(a)

def BesselJ_integral(n, a, b, e):
    integrand = lambda x: x**(n-1) * jv(n, x) * np.exp(-e*x)
    val, err = integrate.quad(integrand, a, b, epsabs=1e-6, limit=1000)
    return val

def load_2pt_data(self, path, z_points, n_batches, batch_size):
    loaded = False
    try:
        loaded_data = np.load(path)
        mean = loaded_data['mean']
        err = loaded_data['err']
        z_points_saved = loaded_data['z_points']
        loaded_data.close()

        if np.array_equal(z_points, z_points_saved):
            loaded = True
        else:
            path = path[:-4]
            path += "_.npz"
    except:
        mean = np.empty(shape=(1))
        err = np.empty(shape=(1))

    if not loaded:
        mean, err = self.check_2pt(z_points, n_batches, batch_size, desc=path)
        os.makedirs(f"data", exist_ok=True)
        np.savez_compressed(path, mean=mean, err=err, z_points=z_points)

    return mean, err

def load_4pt_data(self, path, z_points, n_batches, batch_size):
    loaded = False
    try:
        loaded_data = np.load(path)
        mean4pt = loaded_data['mean4pt']
        err4pt = loaded_data['err4pt']
        z_points_saved = loaded_data['z_points']
        loaded_data.close()

        if np.array_equal(z_points, z_points_saved):
            loaded = True
        else:
            path = path[:-4]
            path += "_.npz"
    except:
        mean4pt = np.empty(shape=(1))
        err4pt = np.empty(shape=(1))

    if not loaded:
        mean4pt, err4pt = self.check_4pt(z_points, n_batches, batch_size)
        os.makedirs(f"data", exist_ok=True)
        np.savez_compressed(path, mean4pt=mean4pt, err4pt=err4pt, z_points=z_points)

    return mean4pt, err4pt

def idea_correlator(x, n, a):
    return a / x**n

def correlator_fit(n, r_points, mean, err):
    # Avoid division issues if r_points has zeros
    mask = r_points != 0

    popt, pcov = curve_fit(
        lambda x,a: idea_correlator(x,n,a),
        r_points[mask],
        mean[mask],
        sigma=err[mask],
        absolute_sigma=True
    )

    a_fit = popt[0]
    a_err = np.sqrt(pcov[0, 0])

    residuals = mean[mask] - idea_correlator(r_points[mask], n, a_fit)
    chi2 = np.sum((residuals / err[mask])**2)
    dof = len(r_points[mask]) - 1  # one parameter
    chi2_red = chi2 / dof

    residuals = mean[mask] - idea_correlator(r_points[mask], n, a_fit)
    chi2 = np.sum((residuals / err[mask])**2)
    dof = len(r_points[mask]) - 1  # one parameter
    chi2_red = chi2 / dof

    return a_fit, a_err, chi2_red

def add_fit_to_plot(n, r_points, mean, err, ax):
    a_fit, a_err, chi2_red = correlator_fit(n, r_points, mean, err)

    # Smooth curve for fit
    r_fit = np.linspace(min(r_points), max(r_points), 200)
    ax.plot(
        r_fit,
        idea_correlator(r_fit, n, a_fit),
        color='gray',
        label=rf'fit: $a/x^{{{n}}}$',
        linewidth=1
    )
    # Add text box with fit results
    ax.text(
        0.05, 0.05,
        rf'$a = {a_fit:.2e} \pm {a_err:.2e}$' '\n'
        rf'$\chi^2/\mathrm{{dof}} = {chi2_red:.2f}$',
        transform=ax.transAxes,
        fontsize=8,
        verticalalignment='bottom',
        horizontalalignment='left'
    )
    # ax.set_xscale('log')
    # ax.set_yscale('log')

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Boson Exact Correlators                                             ║
# ╚══════════════════════════════════════════════════════════════════════╝

def exact_phiphi(z_values, k_min, k_max, epsilon):
    r_values = np.abs(z_values)

    if epsilon == 0:
        Z = np.log(k_max / k_min)
    else:
        Z = expi(-epsilon * k_max) - expi(-epsilon * k_min)
    
    factor = 1 / (2 * Z)
    exact_vals = np.array([factor * BesselJ_integral(0, 2*r_values[i]*k_min, 2*r_values[i]*k_max, epsilon / (2*r_values[i])) for i in range(len(z_values))])
    return exact_vals

def exact_Jphi(z_values, k_min, k_max, epsilon):
    r_values = np.abs(z_values)

    if epsilon == 0:
        Z = np.log(k_max / k_min)
    else:
        Z = expi(-epsilon * k_max) - expi(-epsilon * k_min)

    factor = 1 / (4 * Z * z_values)
    exact_vals = np.array([factor[i] * BesselJ_integral(1, 2*r_values[i]*k_min, 2*r_values[i]*k_max, epsilon / (2*r_values[i])) for i in range(len(z_values))])
    return exact_vals

def exact_JJ(z_values, k_min, k_max, epsilon):
    r_values = np.abs(z_values)

    if epsilon == 0:
        Z = np.log(k_max / k_min)
    else:
        Z = expi(-epsilon * k_max) - expi(-epsilon * k_min)

    factor = -1 / (8 * Z * z_values ** 2)
    exact_vals = np.array([factor[i] * BesselJ_integral(2, 2*r_values[i]*k_min, 2*r_values[i]*k_max, epsilon / (2*r_values[i])) for i in range(len(z_values))])
    return exact_vals

def exact_TT(z_values, k_min, k_max, epsilon, N):
    r_values = np.abs(z_values)

    if epsilon == 0:
        Z = np.log(k_max / k_min)
    else:
        Z = expi(-epsilon * k_max) - expi(-epsilon * k_min)

    factor = 3 / (2048 * N * Z * z_values ** 4)
    exact_vals_1 = np.array([factor[i] * BesselJ_integral(4, 4*r_values[i]*k_min, 4*r_values[i]*k_max, epsilon / (4*r_values[i])) for i in range(len(z_values))])

    factor = 1 / (32 * Z ** 2 * z_values ** 4) * (N - 1) / N
    exact_vals_2 = np.array([factor[i] * BesselJ_integral(2, 2*r_values[i]*k_min, 2*r_values[i]*k_max, epsilon / (2*r_values[i])) ** 2 for i in range(len(z_values))])
    return exact_vals_1 + exact_vals_2

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  BetaGamma Exact Correlators                                         ║
# ╚══════════════════════════════════════════════════════════════════════╝

def exact_betagamma(z_values, k_min, k_max, epsilon):
    r_values = np.abs(z_values)

    if epsilon == 0:
        Z = np.log(k_max / k_min)
    else:
        Z = expi(-epsilon * k_max) - expi(-epsilon * k_min)

    factor = - 1j / (Z * z_values)
    exact_vals = np.array([factor[i] * BesselJ_integral(1, 2*r_values[i]*k_min, 2*r_values[i]*k_max, epsilon / (2*r_values[i])) for i in range(len(z_values))])
    return exact_vals

def exact_dgammabeta(z_values, k_min, k_max, epsilon):
    r_values = np.abs(z_values)

    if epsilon == 0:
        Z = np.log(k_max / k_min)
    else:
        Z = expi(-epsilon * k_max) - expi(-epsilon * k_min)

    factor = - 1j / (2 * Z * z_values ** 2)
    exact_vals = np.array([factor[i] * BesselJ_integral(2, 2*r_values[i]*k_min, 2*r_values[i]*k_max, epsilon / (2*r_values[i])) for i in range(len(z_values))])
    return exact_vals

def exact_betabetagammagamma_1pt(z_values, k_min, k_max, epsilon, N):
    r_values = np.abs(z_values)

    if epsilon == 0:
        Z = np.log(k_max / k_min)
    else:
        Z = expi(-epsilon * k_max) - expi(-epsilon * k_min)

    factor = - np.pi / (32 * Z * N * z_values ** 2)
    exact_vals = np.array([factor[i] * BesselJ_integral(1, 8*r_values[i]*k_min, 8*r_values[i]*k_max, epsilon / (8*r_values[i])) for i in range(len(z_values))])
    return exact_vals

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  WZWSU2 Exact Correlators                                            ║
# ╚══════════════════════════════════════════════════════════════════════╝

def exact_ef(z_values, k_min, k_max, epsilon, N, k):
    r_values = np.abs(z_values)

    if epsilon == 0:
        Z = 2 * np.pi * np.log(k_max / k_min)
    else:
        Z = 2 * np.pi * (expi(-epsilon * k_max) - expi(-epsilon * k_min))

    factor = 1j * np.pi * k / (Z * z_values ** 2)
    exact_vals_1 = np.array([factor[i] * BesselJ_integral(2, 2*r_values[i]*k_min, 2*r_values[i]*k_max, epsilon / (2*r_values[i])) for i in range(len(z_values))])

    # second term depends on z-w and z+3w but at w=0 those are the same
    factor = 2 * np.pi / (N * Z * z_values ** 2)
    exact_vals_2 = np.array([factor[i] * BesselJ_integral(2, 2*r_values[i]*k_min, 2*r_values[i]*k_max, epsilon / (2*r_values[i])) for i in range(len(z_values))])
    return exact_vals_1 + exact_vals_2

def exact_hh(z_values, k_min, k_max, epsilon, N, k):
    """
    checking...
    """
    r_values = np.abs(z_values)

    if epsilon == 0:
        Z = 2 * np.pi * np.log(k_max / k_min)
    else:
        Z = 2 * np.pi * (expi(-epsilon * k_max) - expi(-epsilon * k_min))

    factor = np.pi * (k + 2) / (2 * Z * z_values ** 2)
    exact_vals_1 = np.array([factor[i] * BesselJ_integral(2, 2*r_values[i]*k_min, 2*r_values[i]*k_max, epsilon / (2*r_values[i])) for i in range(len(z_values))])

    factor = 16 * np.pi**2 * (N-1) / (N * Z**2 * z_values ** 2)
    exact_vals_2 = np.array([factor[i] * BesselJ_integral(1, 2*r_values[i]*k_min, 2*r_values[i]*k_max, epsilon / (2*r_values[i]))**2 for i in range(len(z_values))])

    # final term depends on z-w and z+3w but at w=0 those cancel
    # factor = - 32 * np.pi**2 / (Z**2 * z_values ** 2) * (N - 1) / N
    # exact_vals_3 = np.array([factor[i] * BesselJ_integral(1, 2*r_values[i]*k_min, 2*r_values[i]*k_max, epsilon / (2*r_values[i])) ** 2 for i in range(len(z_values))])
    return exact_vals_1 + exact_vals_2# + exact_vals_3


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Grassmann CLASS                                                     ║
# ╚══════════════════════════════════════════════════════════════════════╝

class Grassmann:
    def __init__(self, terms=None):
        """
        Accepts:
        - {int_bitmask: coeff}
        - {tuple_of_indices: coeff}
        """
        self.terms = {}

        if terms:
            for key, value in terms.items():

                if value == 0:
                    continue

                # Case 1: already bitmask
                if isinstance(key, int):
                    mask = key

                # Case 2: tuple like (1,2,3)
                elif isinstance(key, tuple):
                    mask = 0
                    for i in key:
                        if i < 1:
                            raise ValueError("Indices must be >= 1")
                        bit = 1 << (i - 1)

                        # enforce ξ_i^2 = 0
                        if mask & bit:
                            mask = None
                            break

                        mask |= bit

                    if mask is None:
                        continue  # zero term

                else:
                    raise TypeError(f"Invalid key type: {type(key)}")

                # accumulate (in case duplicates appear)
                self.terms[mask] = self.terms.get(mask, 0) + value

        self._clean()

    def _clean(self):
        self.terms = {k: v for k, v in self.terms.items() if v != 0}

    __array_priority__ = 1000

    # ---------- printing ----------
    def __repr__(self):
        if not self.terms:
            return "0"

        def bits_to_xi(mask):
            i = 1
            out = []
            while mask:
                if mask & 1:
                    out.append(f"ξ{i}")
                mask >>= 1
                i += 1
            return "".join(out)

        parts = []
        for mask, coeff in sorted(self.terms.items(), key=lambda x: (bin(x[0]).count("1"), x[0])):
            if coeff == 0:
                continue

            if mask == 0:
                parts.append(f"{coeff}")
                continue

            xi = bits_to_xi(mask)

            if coeff == 1:
                parts.append(xi)
            elif coeff == -1:
                parts.append(f"-{xi}")
            else:
                parts.append(f"{coeff}{xi}")

        result = parts[0]
        for part in parts[1:]:
            if part.startswith("-"):
                result += " - " + part[1:]
            else:
                result += " + " + part

        return result

    # ---------- algebra ----------
    def __add__(self, other):
        if isinstance(other, (int, float, complex)):
            other = Grassmann({0: other})

        result = self.terms.copy()
        for k, v in other.terms.items():
            result[k] = result.get(k, 0) + v

        return Grassmann(result)

    def __radd__(self, other):
        if isinstance(other, (int, float, complex)):
            # treat scalar as scalar Grassmann element
            return Grassmann({0: other}) + self
        return NotImplemented

    def __neg__(self):
        return Grassmann({k: -v for k, v in self.terms.items()})

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        # scalar multiplication
        if isinstance(other, (int, float, complex)):
            return Grassmann({k: v * other for k, v in self.terms.items()})

        # Grassmann multiplication
        result = {}

        for a, ca in self.terms.items():
            for b, cb in other.terms.items():

                # zero if overlap (ξ_i^2 = 0)
                if a & b:
                    continue

                sign = self._sign(a, b)
                new_mask = a ^ b

                val = result.get(new_mask, 0) + sign * ca * cb
                if val != 0:
                    result[new_mask] = val
                elif new_mask in result:
                    del result[new_mask]

        return Grassmann(result)
    
    def __rmul__(self, other):
        # handles scalar * Grassmann
        if isinstance(other, (int, float, complex)):
            return Grassmann({k: other * v for k, v in self.terms.items()})
        return NotImplemented
    
    def __truediv__(self, other):
        if isinstance(other, (int, float, complex)):
            return Grassmann({k: v / other for k, v in self.terms.items()})
        return NotImplemented
    
    def __pow__(self, n):
        """
        Compute self ** n for nonnegative integer n
        """
        if not isinstance(n, int):
            raise TypeError("Power must be an integer")

        if n < 0:
            raise ValueError("Negative powers are not supported for Grassmann elements")

        # A^0 = 1
        if n == 0:
            return Grassmann({0: 1})

        # A^1 = A
        if n == 1:
            return self

        # exponentiation by squaring (efficient)
        result = Grassmann({0: 1})

        for i in range(n):
            result = result * self

            if not result.terms:
                break

        return result

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__":
            return NotImplemented

        # Extract Grassmann inputs
        args = []
        for x in inputs:
            if isinstance(x, Grassmann):
                args.append(x)
            else:
                return NotImplemented

        # Unary functions
        if ufunc == np.exp:
            return args[0].exp()

        elif ufunc == np.sin:
            return args[0].sin()

        elif ufunc == np.cos:
            return args[0].cos()

        # Binary ops (optional)
        elif ufunc == np.add:
            return args[0] + args[1]

        elif ufunc == np.subtract:
            return args[0] - args[1]

        elif ufunc == np.multiply:
            return args[0] * args[1]

        return NotImplemented

    # ---------- sign computation ----------
    def _sign(self, a, b):
        """
        Compute sign from swapping variables:
        number of swaps needed to move b past a
        """
        sign = 1

        x = a
        while x:
            i = (x & -x)  # lowest set bit
            x ^= i
            if bin(b & (i - 1)).count("1") % 2:
                sign *= -1

        return sign
    
    def integrate(self, variables):
        """
        Berezin integral over given variables in order:
        ∫ dξ_{i_k} ... dξ_{i_1}
        
        variables: list like [1,2,3]
        """

        # target mask
        mask = 0
        for i in variables:
            mask |= 1 << (i - 1)

        coeff = self.terms.get(mask, 0)

        if coeff == 0:
            return 0

        # compute sign from ordering
        # canonical order is ξ1 ξ2 ξ3 ...
        # integration order is reversed: dξ_n ... dξ_1
        sign = self._integration_sign(mask, variables)

        return sign * coeff
    
    def _integration_sign(self, mask, variables):
        """
        Compute sign depending on ordering of variables
        """

        # Extract indices from mask (sorted)
        present = []
        i = 1
        m = mask
        while m:
            if m & 1:
                present.append(i)
            m >>= 1
            i += 1

        # Count permutation parity to match 'variables'
        sign = 1
        perm = present.copy()

        for i in range(len(variables)):
            if perm[i] != variables[i]:
                j = perm.index(variables[i], i)
                perm[i], perm[j] = perm[j], perm[i]
                sign *= -1

        return sign

    def exp(self):
        scalar = self.terms.get(0, 0)
    
        # nilpotent part
        nil_terms = {k: v for k, v in self.terms.items() if k != 0}
        N = Grassmann(nil_terms)

        result = Grassmann({0: 1})
        term = Grassmann({0: 1})

        while True:
            term = term * N
            if not term.terms:
                break
            result = result + Grassmann({m: c for m, c in term.terms.items()})

        return math.exp(scalar) * result
    
    def sin(self):
        scalar = self.terms.get(0, 0)
    
        # nilpotent part
        nil_terms = {k: v for k, v in self.terms.items() if k != 0}
        N = Grassmann(nil_terms)

        result = N
        term = N
        sign = -1

        while term.terms:
            term = term * N * N
            result = result + sign*term
            sign *= -1

        return np.sin(scalar)*result
    
    def cos(self):
        scalar = self.terms.get(0, 0)
    
        # nilpotent part
        nil_terms = {k: v for k, v in self.terms.items() if k != 0}
        N = Grassmann(nil_terms)

        result = Grassmann({0: 1})
        term = Grassmann({0: 1})
        sign = -1

        while term.terms:
            term = term * N * N
            result = result + sign*term
            sign *= -1

        return np.cos(scalar)*result

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Boson CLASS                                                         ║
# ╚══════════════════════════════════════════════════════════════════════╝

class Boson:
    """
    Monte-Carlo estimator for cosnet boson OPE verification.

    Parameters
    ----------
    N      : int   – number of cosine modes
    k_min  : float – lower IR cutoff for |W|
    k_max  : float – upper UV cutoff for |W|
    """

    def __init__(self, N: int = 1, k_min: float = 1e-3, k_max: float = 10.0, epsilon: float = 0.1):
        self.N     = N
        self.k_min = k_min
        self.k_max = k_max
        self.epsilon = epsilon

        if k_min == 0:
            raise ValueError("k_min cannot be null")

    # ------------------------------------------------------------------
    #  CORE FIELD SAMPLER
    # ------------------------------------------------------------------

    def _get_batches(self, batch_size: int, z_points, seed=None):
        """
        Draw `batch_size` random realizations of the N-mode field and
        evaluate phi, J, T at every point `z_points` and at
        the origin `(0,0)`.

        Random Variables
        ----------------
        ai ~ N(0,s)
            There are `N` such real-valued variables which are iid following a normal distribution. We use `cp.random.normal(size=(B, N))`.
        Wi ~ pA
            There are `N` such complex-valued variables which are iid following a log-distribution on the annulus. We use `u = cp.random.random(size=(B, N))` together with `k = K_MIN * (K_MAX / K_MIN) ** u` for the moduli and `cp.random.uniform(0., 2. * cp.pi, (B, N))` for the angles.
        gamma_i ~ Unif(0,2pi)
            There are `N` such real-valued variables which are iid following a uniform distribution on the interval `[0,2pi]`. We use `cp.random.uniform(0., 2. * cp.pi, (B, N))`.

        Parameters
        ----------
        xz, yz : 1-D array-like of length n_z  (real coordinates of z-points)

        Returns  (all on the cupy/numpy device that cp points to)
        -------
        phi_z : (B, n_z)   H_z  : (B, n_z)   Ep_z : (B, n_z)   Em_z : (B, n_z)
        phi_0 : (B,)        H_0  : (B,)        Ep_0 : (B,)        Em_0 : (B,)
        """
        if seed is not None:
            cp.random.seed(seed)

        B, N = batch_size, self.N

        # Momentum sampling: log-uniform |k|, uniform angle
        u = cp.random.random(size=(B,N))
        k = self.k_min * (self.k_max / self.k_min) ** u
        angles = cp.random.uniform(0., 2. * cp.pi, (B, N))
        gamma = cp.random.uniform(0., 2. * cp.pi, (B, N))
        a = cp.random.normal(size=(B, N))
        
        # use regulated distribution:
        # regulator = cp.exp(-self.epsilon * k) # (B, N)
        regulator_prod = cp.exp(-self.epsilon * cp.sum(k, axis=1)) # (B,)
        if cp.mean(regulator_prod) == 0.0:
            # prevent dividing by zero
            regulator_prod = cp.ones(B)
        else:
            regulator_prod = regulator_prod / cp.mean(regulator_prod)
        
        W  = k * cp.exp(1j * angles)    # (B, N)
        Wb  = k * cp.exp(-1j * angles)  # (B, N)

        inv_sqN = 1.0 / cp.sqrt(N)

        # ──────────── at the origin  (args = gamma) ──────────────────────────────
        phi_0 = inv_sqN * cp.sum(a * cp.cos(gamma), axis=1)                # (B,)
        J_0   = - inv_sqN * cp.sum(a * W * cp.sin(gamma), axis=1)          # (B,)
        T_0   = J_0 * J_0                                                  # (B,)

        # ──────────── at each z-point ─────────────────────────────────────────────
        # args[b, i, j] = kx[b,i]*xz[j] + ky[b,i]*yz[j] + gamma[b,i]
        args = (W[:, :, None] * z_points[None, None, :] + Wb[:, :, None] * cp.conjugate(z_points[None, None, :]) + gamma[:, :, None]) # (B, N, n_z)

        # we sampled using the log-distribution for k
        # if epsilon != 0, the regulator term changes that distribution
        # we sample from it by doing f(k)*exp(-e*k) / mean(exp(-e*k))
        phi_z = inv_sqN * cp.sum(a[:, :, None] * cp.cos(args), axis=1)                  # (B, n_z)
        J_z   = - inv_sqN * cp.sum(a[:, :, None] * W[:, :, None] * cp.sin(args), axis=1)# (B, n_z)
        T_z = J_z * J_z / N # (B, n_z)

        return phi_0, phi_z, J_0, J_z, T_0, T_z, regulator_prod

    # ------------------------------------------------------------------
    #  OPE CHECK 2pt functions
    # ------------------------------------------------------------------

    def check_2pt(self, z_points, n_batches: int = 200, batch_size: int = 500, desc="Computing 2pt functions"):
        """
        Estimate  <φ(z)φ(0)>, <J(z)J(0)>, <T(z)T(0)>, <J(z)φ(0)>, <T(z)φ(0)>, <T(z)J(0)>  for each z in `z_points`.

        Returns
        -------
        mean  : float   (6, n_z)   – Abs[ <φ(z)φ(0)>, <J(z)J(0)>, <T(z)T(0)>, <J(z)φ(0)>, <T(z)φ(0)>, <T(z)J(0)> ]
        err   : float   (6, n_z)   – standard error of the mean
        """
        z_cp = cp.asarray(z_points, dtype=cp.complex128) # GPU copy used inside estimator
        # A = cp.empty((n_batches, 6, len(z_cp)), dtype=cp.complex128)
    
        # # save Monte Carlo values for each batch and estimate error
        # for b in tqdm(range(n_batches), desc=desc, leave=True):
        #     phi_0, phi_z, J_0, J_z, T_0, T_z, reg = self._get_batches(batch_size, z_cp, seed=b*self.N)
        #     A[b,0] = cp.mean(phi_z * phi_0[:, None] * reg[:, None], axis=0)   # (n_z,)
        #     A[b,1] = cp.mean(J_z * J_0[:, None] * reg[:, None], axis=0)       # (n_z,)
        #     A[b,2] = cp.mean(T_z * T_0[:, None] * reg[:, None], axis=0)       # (n_z,)
        #     A[b,3] = cp.mean(J_z * phi_0[:, None] * reg[:, None], axis=0)     # (n_z,)
        #     A[b,4] = cp.mean(T_z * phi_0[:, None] * reg[:, None], axis=0)     # (n_z,)
        #     A[b,5] = cp.mean(T_z * J_0[:, None] * reg[:, None], axis=0)       # (n_z,)

        # mean = cp.mean(A, axis=0)
        # err  = cp.abs(cp.std(A, axis=0, ddof=1) / cp.sqrt(n_batches)) # (6, n_z)
        # return _to_numpy(mean), _to_numpy(err)  

        mean = cp.zeros((6, len(z_cp)), dtype=cp.complex128)
        M2   = cp.zeros((6, len(z_cp)), dtype=cp.float64)
        count = 0

        # save monte carlo values for each batch and estimate error
        for b in tqdm(range(n_batches), desc=desc, leave=True):
            phi_0, phi_z, J_0, J_z, T_0, T_z, reg = self._get_batches(batch_size, z_cp, seed=b*self.N)

            batch = cp.empty((6, len(z_cp)), dtype=cp.complex128)

            batch[0] = cp.mean(phi_z * phi_0[:, None] * reg[:, None], axis=0)
            batch[1] = cp.mean(J_z * J_0[:, None] * reg[:, None], axis=0)    
            batch[2] = cp.mean(T_z * T_0[:, None] * reg[:, None], axis=0)    
            batch[3] = cp.mean(J_z * phi_0[:, None] * reg[:, None], axis=0)  
            batch[4] = cp.mean(T_z * phi_0[:, None] * reg[:, None], axis=0)  
            batch[5] = cp.mean(T_z * J_0[:, None] * reg[:, None], axis=0)    

            count += 1
            delta = batch - mean
            mean += delta / count
            delta2 = batch - mean
            M2 += (delta * cp.conj(delta2)).real

        variance = M2 / (count - 1)             # sample variance
        err = cp.sqrt(variance / count)        # standard error of the mean

        return _to_numpy(mean), _to_numpy(err)

    def check_4pt(self, z_points, n_batches: int = 200, batch_size: int = 500, desc="Computing 4pt functions"):
        """
        Estimate  <φ(z)φ(w)φ(u)φ(0)>, <J(z)J(w)J(u)J(0)>  for each z,w,u in `z_points`.

        Returns
        -------
        mean  : float   (6, n_z, n_z, n_z)   – Abs[ <φ(z)φ(w)φ(u)φ(0)>, <J(z)J(w)J(u)J(0)> ]
        err   : float   (6, n_z, n_z, n_z)   – standard error of the mean
        """
        z_cp = cp.asarray(z_points, dtype=cp.complex128) # GPU copy used inside estimator
        # A = cp.empty((n_batches, 2, len(z_cp)), dtype=cp.complex128)
    
        # # save Monte Carlo values for each batch and estimate error
        # for b in tqdm(range(n_batches), desc=desc, leave=True):
        #     phi_0, phi_z, J_0, J_z, _, _, reg = self._get_batches(batch_size, z_cp, seed=b*self.N)
        #     A[b,0] = cp.mean(phi_z * phi_0[:,None] * phi_0[:,None] * phi_0[:,None] * reg[:,None], axis=0)   # (n_z,)
        #     A[b,1] = cp.mean(J_z * J_0[:,None] * J_0[:,None] * J_0[:,None] * reg[:,None], axis=0) # (n_z,)

        # mean = cp.mean(A, axis=0)
        # err  = cp.abs(cp.std(A, axis=0, ddof=1) / cp.sqrt(n_batches)) # (2, n_z,)
        # return _to_numpy(mean), _to_numpy(err) 

        mean = cp.zeros((2, len(z_cp)), dtype=cp.complex128)
        M2   = cp.zeros((2, len(z_cp)), dtype=cp.float64)
        count = 0

        # save monte carlo values for each batch and estimate error
        for b in tqdm(range(n_batches), desc=desc, leave=True):
            phi_0, phi_z, J_0, J_z, _, _, reg = self._get_batches(batch_size, z_cp, seed=b*self.N)

            batch = cp.empty((2, len(z_cp)), dtype=cp.complex128)

            batch[0] = cp.mean(phi_z * phi_0[:,None] * phi_0[:,None] * phi_0[:,None] * reg[:,None], axis=0)
            batch[1] = cp.mean(J_z * J_0[:,None] * J_0[:,None] * J_0[:,None] * reg[:,None], axis=0)

            count += 1
            delta = batch - mean
            mean += delta / count
            delta2 = batch - mean
            M2 += (delta * cp.conj(delta2)).real

        variance = M2 / (count - 1)             # sample variance
        err = cp.sqrt(variance / count)        # standard error of the mean

        return _to_numpy(mean), _to_numpy(err)   

    # ------------------------------------------------------------------
    #  CONVENIENCE: run all checks and produce a diagnostic figure
    # ------------------------------------------------------------------

    def plot_2pt(self, n_z: int = 30, z_min: complex = 1e-1, z_max: complex = 5,
                n_batches: int = 200, batch_size: int = 500):
        """
        Run all three OPE checks along the positive real axis and produce
        a four-panel diagnostic figure.

        Parameters
        ----------
        n_z        : number of z-points (log-spaced between z_min and z_max)
        z_min/max  : spatial range (should satisfy r_min << 1/z_max and
                     r_max >> 1/z_min for the MC to be in the right regime)
        n_batches  : number of independent MC batches
        batch_size : samples per batch

        Returns
        -------
        fig : matplotlib Figure
        results : dict  with all raw data
        """

        z_points = np.linspace(np.real(z_min), np.real(z_max), n_z) + 1j * np.linspace(np.imag(z_min), np.imag(z_max), n_z)
        r_points = np.abs(z_points)

        print(f"\n{'='*60}")
        print(f"  Boson OPE verification  |  N = {self.N:,}")
        print(f"  k ∈ [{self.k_min:.2g}, {self.k_max:.2g}]  |"
              f"  {n_batches} batches × {batch_size} samples")
        print(f"{'='*60}")

        # ────────────────────────────────────────────────────────────────
        path = f'data/boson_N={self.N}_KMIN={self.k_min}_KMAX={self.k_max}_samples={n_batches*batch_size:.2e}_e={self.epsilon}.npz'
        mean, err = load_2pt_data(self, path, z_points, n_batches, batch_size)

        mean = np.abs(mean)

        # ── Figure ──────────────────────────────────────────────────────
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        epsilon_string = rf"$\epsilon={self.epsilon}$, " if self.epsilon>0 else ""
        fig.suptitle(rf"Boson 2pt functions  (N={self.N}, " + epsilon_string + 
                     f"{n_batches}×{batch_size} MC samples\n"
                     rf"$\Lambda_{{\mathrm{{IR}}}}={self.k_min}$, $\Lambda_{{\mathrm{{UV}}}}={self.k_max}$)", fontsize=13)

        # Panel 1 – φ(z)φ(0)
        ax = axes[0,0]
        ax.errorbar(r_points, mean[0], yerr=err[0], fmt='o', ms=1, color='C0',
                    ecolor='C0', alpha=0.8, label=rf'MC: $|\langle\phi(z)\phi(0)\rangle|$')
        ax.plot(r_points, np.abs(exact_phiphi(r_points, self.k_min, self.k_max, self.epsilon)), label=rf'exact: $|\langle\phi(z)\phi(0)\rangle|$', linewidth=1, color='black')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle\phi(z)\phi(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 2 – J(z)J(0)
        ax = axes[0,1]
        ax.errorbar(r_points, mean[1], yerr=err[1], fmt='o', ms=1, color='C1',
                    ecolor='C1', alpha=0.8, label=rf'MC: $|\langle J(z)J(0) \rangle|$')
        ax.plot(r_points, np.abs(exact_JJ(r_points, self.k_min, self.k_max, self.epsilon)), label=rf'exact: $|\langle J(z)J(0) \rangle|$', linewidth=1, color='black')
        add_fit_to_plot(2, r_points, mean[1], err[1], ax)
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle J(z)J(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 3 – T(z)T(0)
        ax = axes[0,2]
        ax.errorbar(r_points, mean[2], yerr=err[2], fmt='o', ms=1, color='C2',
                    ecolor='C2', alpha=0.8, label=rf'MC: $|\langle T(z)T(0) \rangle|$')
        ax.plot(r_points, np.abs(exact_TT(r_points, self.k_min, self.k_max, self.epsilon, self.N)), label=rf'exact: $|\langle T(z)T(0) \rangle|$', linewidth=1, color='black')
        add_fit_to_plot(4, r_points, mean[2], err[2], ax)
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle T(z)T(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 4 – J(z)φ(0)
        ax = axes[1,0]
        ax.errorbar(r_points, mean[3], yerr=err[3], fmt='o', ms=1, color='C3',
                    ecolor='C3', alpha=0.8, label=rf'MC: $|\langle J(z)\phi(0) \rangle|$')
        ax.plot(r_points, np.abs(exact_Jphi(r_points, self.k_min, self.k_max, self.epsilon)), label=rf'exact: $|\langle J(z)\phi(0) \rangle|$', linewidth=1, color='black')
        add_fit_to_plot(1, r_points, mean[3], err[3], ax)
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle J(z)\phi(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 5 – T(z)φ(0)
        ax = axes[1,1]
        ax.errorbar(r_points, mean[4], yerr=err[4], fmt='o', ms=1, color='C4',
                    ecolor='C4', alpha=0.8, label=rf'MC: $|\langle T(z)\phi(0) \rangle|$')
        ax.axhline(0, color='k', ls='--', label=rf'exact: $|\langle T(z)\phi(0) \rangle|$')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle T(z)\phi(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 6 – T(z)J(0)
        ax = axes[1,2]
        ax.errorbar(r_points, mean[5], yerr=err[5], fmt='o', ms=1, color='C5',
                    ecolor='C5', alpha=0.8, label=rf'MC: $|\langle T(z)J(0) \rangle|$')
        ax.axhline(0, color='k', ls='--', label=rf'exact: $|\langle T(z)J(0) \rangle|$')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle T(z)J(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig("boson_opes.pdf", dpi=300, bbox_inches="tight")
        plt.show()

        return fig

    def plot_4pt(self, n_z: int = 30, z_min: complex = 1e-1, z_max: complex = 5,
                n_batches: int = 200, batch_size: int = 500):
        """
        

        Parameters
        ----------
        n_z        : number of z-points (log-spaced between z_min and z_max)
        z_min/max  : spatial range (should satisfy r_min << 1/z_max and
                     r_max >> 1/z_min for the MC to be in the right regime)
        n_batches  : number of independent MC batches
        batch_size : samples per batch

        Returns
        -------
        fig : matplotlib Figure
        results : dict  with all raw data
        """

        z_points = np.linspace(np.real(z_min), np.real(z_max), n_z) + 1j * np.linspace(np.imag(z_min), np.imag(z_max), n_z)
        r_points = np.abs(z_points)

        print(f"\n{'='*60}")
        print(f"  Boson Monte Carlo  |  N = {self.N:,} | e = {self.epsilon}")
        print(f"  k ∈ [{self.k_min:.2g}, {self.k_max:.2g}]  |"
              f"  {n_batches} batches × {batch_size} samples")
        print(f"{'='*60}")

        # ────────────────────────────────────────────────────────────────
        path = f'data/boson_N={self.N}_KMIN={self.k_min}_KMAX={self.k_max}_samples={n_batches*batch_size:.2e}_e={self.epsilon}.npz'
        mean, err = load_4pt_data(self, path, z_points, n_batches, batch_size)

        mean = np.abs(mean)

        # ── Figure ──────────────────────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        epsilon_string = rf"$\epsilon={self.epsilon}$, " if self.epsilon>0 else ""
        fig.suptitle(rf"Boson 4pt functions  (N={self.N}, " + epsilon_string + rf"$\Lambda_{{\mathrm{{IR}}}}={self.k_min}$, $\Lambda_{{\mathrm{{UV}}}}={self.k_max}$, {n_batches}×{batch_size} MC samples)", fontsize=13)

        # Panel 1 – φ(z)φ(w)φ(u)φ(0)
        ax = axes[0]
        # ax.plot_surface(r_points, r_points, mean[0,:,:,0], cmap='viridis')
        ax.errorbar(r_points, mean[0], yerr=err[0], fmt='o', ms=1, color='C0',
                   ecolor='C0', alpha=0.8, label=rf'MC: $|\langle\phi(z)\phi(0)\phi(0)\phi(0)\rangle|$')
        # ax.plot(r_points, np.abs(exact_phiphi(r_points, self.k_min, self.k_max, self.epsilon)), label=rf'exact: $|\langle\phi(z)\phi(0)\rangle|$', linewidth=1, color='black')
        add_fit_to_plot(0.125, r_points, mean[0], err[0], ax)
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle\phi(z)\phi(0)\phi(0)\phi(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 2 – J(z)J(w)J(u)J(0)
        ax = axes[1]
        # ax.plot_surface(r_points, r_points, mean[1,:,:,0], cmap='viridis')
        ax.errorbar(r_points, mean[1], yerr=err[1], fmt='o', ms=1, color='C1',
                   ecolor='C1', alpha=0.8, label=rf'MC: $|\langle J(z)J(0)J(0)J(0) \rangle|$')
        # ax.plot(r_points, np.abs(exact_JJ(r_points, self.k_min, self.k_max, self.epsilon)), label=rf'exact: $|\langle J(z)J(0) \rangle|$', linewidth=1, color='black')
        add_fit_to_plot(4, r_points, mean[1], err[1], ax)
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle J(z)J(0)J(0)J(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig("boson_4pt.pdf", dpi=300, bbox_inches="tight")
        plt.show()

        return fig

    def plot_TT_change_N(self, N_min: int = 1, N_max: int = 100, N_num:int = 10, n_z: int = 30, z_min: complex = 1e-1, z_max: complex = 5,
                n_batches: int = 200, batch_size: int = 500):
        """
        Run TT OPE and compare to exact results for different N.

        Parameters
        ----------
        n_z        : number of z-points (log-spaced between z_min and z_max)
        z_min/max  : spatial range (should satisfy r_min << 1/z_max and
                     r_max >> 1/z_min for the MC to be in the right regime)
        n_batches  : number of independent MC batches
        batch_size : samples per batch

        Returns
        -------
        fig : matplotlib Figure
        """

        z_points = np.linspace(np.real(z_min), np.real(z_max), n_z) + 1j * np.linspace(np.imag(z_min), np.imag(z_max), n_z)
        r_points = np.abs(z_points)

        # ── Figure ──────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 8))
        epsilon_string = rf"$\epsilon={self.epsilon}$, " if self.epsilon>0 else ""
        fig.suptitle(rf"TT 2pt functions  (${N_min} \leq N \leq {N_max}$, " + epsilon_string +
                    f"{n_batches}×{batch_size} MC samples\n"
                    rf"$\Lambda_{{\mathrm{{IR}}}}={self.k_min}$, $\Lambda_{{\mathrm{{UV}}}}={self.k_max}$)", fontsize=13)
        
        for i, N in enumerate(range(N_min, N_max+1, N_num)):
            self.N = N

            # ────────────────────────────────────────────────────────────────
            path = f'data/boson_N={self.N}_KMIN={self.k_min}_KMAX={self.k_max}_samples={n_batches*batch_size:.2e}_e={self.epsilon}.npz'
            mean, err = load_2pt_data(self, path, z_points, n_batches, batch_size)
            
            mean = np.abs(mean)

            ax.errorbar(r_points, mean[2], yerr=err[2], fmt='o', ms=1, color=f'C{i}',
                        ecolor=f'C{i}', alpha=0.8, label=rf'MC: $N={N}$')
            ax.plot(r_points, np.abs(exact_TT(r_points, self.k_min, self.k_max, self.epsilon, self.N)), linewidth=1, color='black')
            ax.set_xlabel(r'$|z|$')
            ax.set_title(rf'$|\langle T(z)T(0) \rangle|$')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig("boson_TT_ope_N.pdf", dpi=300, bbox_inches="tight")
        plt.show()

        return fig
    
    def plot_TT_change_UV(self, UV_min: int = 1, UV_max: int = 100, UV_num:int = 10, n_z: int = 30, z_min: complex = 1e-1, z_max: complex = 5,
                n_batches: int = 200, batch_size: int = 500):
        """
        Run TT OPE and compare to exact results for different K_MAX (on a logscale).

        Parameters
        ----------
        n_z        : number of z-points (log-spaced between z_min and z_max)
        z_min/max  : spatial range (should satisfy r_min << 1/z_max and
                     r_max >> 1/z_min for the MC to be in the right regime)
        n_batches  : number of independent MC batches
        batch_size : samples per batch

        Returns
        -------
        fig : matplotlib Figure
        """

        z_points = np.linspace(np.real(z_min), np.real(z_max), n_z) + 1j * np.linspace(np.imag(z_min), np.imag(z_max), n_z)
        r_points = np.abs(z_points)

        # ── Figure ──────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 8))
        epsilon_string = rf"$\epsilon={self.epsilon}$, " if self.epsilon>0 else ""
        fig.suptitle(rf"TT 2pt functions  ($N={self.N}$, " + epsilon_string +
                    f"{n_batches}×{batch_size} MC samples\n"
                    rf"$\Lambda_{{\mathrm{{IR}}}}={self.k_min}$, ${UV_min} \leq \Lambda_{{\mathrm{{UV}}}} \leq {UV_max}$)", fontsize=13)
        
        UV_values = np.logspace(UV_min, UV_max+1, UV_num)
        for i, UV in enumerate(UV_values):
            self.k_max = UV

            # ────────────────────────────────────────────────────────────────
            path = f'data/boson_N={self.N}_KMIN={self.k_min}_KMAX={self.k_max}_samples={n_batches*batch_size:.2e}_e={self.epsilon}.npz'
            mean, err = load_2pt_data(self, path, z_points, n_batches, batch_size)

            mean = np.abs(mean)

            ax.errorbar(r_points, mean[2], yerr=err[2], fmt='o', ms=1, color=f'C{i}',
                        ecolor=f'C{i}', alpha=0.8, label=rf'MC: $\Lambda_{{\mathrm{{UV}}}}={UV}$')
            ax.plot(r_points, np.abs(exact_TT(r_points, self.k_min, self.k_max, self.epsilon, self.N)), linewidth=1, color='black')
            ax.set_xlabel(r'$|z|$')
            ax.set_title(rf'$|\langle T(z)T(0) \rangle|$')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig("boson_TT_ope_UV.pdf", dpi=300, bbox_inches="tight")
        plt.show()

        return fig

    def plot_phiphi_change_N(self, N_min: int = 1, N_max: int = 100, N_num:int = 10, n_z: int = 30, z_min: complex = 1e-1, z_max: complex = 5,
                n_batches: int = 200, batch_size: int = 500):
        """
        Run phiphi OPE and compare to exact results for different N.

        Parameters
        ----------
        n_z        : number of z-points (log-spaced between z_min and z_max)
        z_min/max  : spatial range (should satisfy r_min << 1/z_max and
                     r_max >> 1/z_min for the MC to be in the right regime)
        n_batches  : number of independent MC batches
        batch_size : samples per batch

        Returns
        -------
        fig : matplotlib Figure
        """

        z_points = np.linspace(np.real(z_min), np.real(z_max), n_z) + 1j * np.linspace(np.imag(z_min), np.imag(z_max), n_z)
        r_points = np.abs(z_points)

        # ── Figure ──────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 8))
        epsilon_string = rf"$\epsilon={self.epsilon}$, " if self.epsilon>0 else ""
        fig.suptitle(rf"$\phi\phi$ 2pt functions  (${N_min} \leq N \leq {N_max}$, " + epsilon_string +
                    f"{n_batches}×{batch_size} MC samples\n"
                    rf"$\Lambda_{{\mathrm{{IR}}}}={self.k_min}$, $\Lambda_{{\mathrm{{UV}}}}={self.k_max}$)", fontsize=13)
        
        for i, N in enumerate(range(N_min, N_max+1, N_num)):
            self.N = N

            # ────────────────────────────────────────────────────────────────
            path = f'data/boson_N={self.N}_KMIN={self.k_min}_KMAX={self.k_max}_samples={n_batches*batch_size:.2e}_e={self.epsilon}.npz'
            mean, err = load_2pt_data(self, path, z_points, n_batches, batch_size)

            mean = np.abs(mean)

            ax.errorbar(r_points, mean[0], yerr=err[0], fmt='o', ms=1, color=f'C{i}',
                        ecolor=f'C{i}', alpha=0.8, label=rf'MC: $N={N}$')
            ax.plot(r_points, np.abs(exact_phiphi(r_points, self.k_min, self.k_max, self.epsilon)), linewidth=1, color='black')
            ax.set_xlabel(r'$|z|$')
            ax.set_title(rf'$|\langle \phi(z)\phi(0) \rangle|$')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig("boson_phiphi_ope.pdf", dpi=300, bbox_inches="tight")
        plt.show()

        return fig
    
    def plot_JJ_change_N(self, N_min: int = 1, N_max: int = 100, N_num:int = 10, n_z: int = 30, z_min: complex = 1e-1, z_max: complex = 5,
                n_batches: int = 200, batch_size: int = 500):
        """
        Run JJ OPE and compare to exact results for different N.

        Parameters
        ----------
        n_z        : number of z-points (log-spaced between z_min and z_max)
        z_min/max  : spatial range (should satisfy r_min << 1/z_max and
                     r_max >> 1/z_min for the MC to be in the right regime)
        n_batches  : number of independent MC batches
        batch_size : samples per batch

        Returns
        -------
        fig : matplotlib Figure
        """

        z_points = np.linspace(np.real(z_min), np.real(z_max), n_z) + 1j * np.linspace(np.imag(z_min), np.imag(z_max), n_z)
        r_points = np.abs(z_points)

        # ── Figure ──────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 8))
        epsilon_string = rf"$\epsilon={self.epsilon}$, " if self.epsilon>0 else ""
        fig.suptitle(rf"$JJ$ 2pt functions  (${N_min} \leq N \leq {N_max}$, " + epsilon_string +
                    f"{n_batches}×{batch_size} MC samples\n"
                    rf"$\Lambda_{{\mathrm{{IR}}}}={self.k_min}$, $\Lambda_{{\mathrm{{UV}}}}={self.k_max}$)", fontsize=13)
        
        for i, N in enumerate(range(N_min, N_max+1, N_num)):
            self.N = N

            # ────────────────────────────────────────────────────────────────
            path = f'data/boson_N={self.N}_KMIN={self.k_min}_KMAX={self.k_max}_samples={n_batches*batch_size:.2e}_e={self.epsilon}.npz'
            mean, err = load_2pt_data(self, path, z_points, n_batches, batch_size)

            mean = np.abs(mean)

            ax.errorbar(r_points, mean[1], yerr=err[1], fmt='o', ms=1, color=f'C{i}',
                        ecolor=f'C{i}', alpha=0.8, label=rf'MC: $N={N}$')
            ax.plot(r_points, np.abs(exact_JJ(r_points, self.k_min, self.k_max, self.epsilon)), linewidth=1, color='black')
            ax.set_xlabel(r'$|z|$')
            ax.set_title(rf'$|\langle J(z)J(0) \rangle|$')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig("boson_JJ_ope.pdf", dpi=300, bbox_inches="tight")
        plt.show()

        return fig

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  Majorana Fermion CLASS                                              ║
# ╚══════════════════════════════════════════════════════════════════════╝

class MajoranaFermion:
    """
    Monte-Carlo estimator for cosnet Majorana fermion OPE verification.

    Parameters
    ----------
    N      : int   – number of sine/cosine modes
    k_min  : float – lower IR cutoff for |W|
    k_max  : float – upper UV cutoff for |W|
    """

    # Define sum ξ2i ξ2i+1
    # exponent = 0
    # for i in range(N):
    #     exponent += Grassmann({(2*i+1, 2*i+2): 1})

    # dist = np.exp(-exponent)

    # u = np.random.random(size=(N,))
    # k = K_MIN * (K_MAX / K_MIN) ** u
    # angles = np.random.uniform(0., 2. * np.pi, (N,))
    
    # W  = k * np.exp(1j * angles)
    # Wb  = k * np.exp(-1j * angles)

    # ui = np.sqrt(2*k)*np.exp(1j*angles/2)*np.cos(W)
    # vi = np.sqrt(2*k)*np.exp(1j*angles/2)*np.sin(W)

    # psi = Grassmann({})
    # for i in range(N):
    #     psi += Grassmann({(2*i+1,): ui[i]})
    #     psi += Grassmann({(2*i+2,): vi[i]})
    # psi = psi/np.sqrt(N)

    # # print("P(ξ) =", dist)
    # print("psi = ", psi)
    # print("psi^2 = ", psi**2)
    # print("int exp(e) = ", np.exp(-exponent).integrate(np.arange(N)))
    # exit()

    def __init__(self, N: int = 1, k_min: float = 1e-3, k_max: float = 10.0, epsilon: float = 0.1):
        self.N     = N
        self.k_min = k_min
        self.k_max = k_max
        self.epsilon = epsilon

        if k_min == 0:
            raise ValueError("k_min cannot be null")
        
    def _get_batches(self, batch_size: int, z_points, seed=None):
        """
        Draw `batch_size` random realizations of the N-mode field and
        evaluate psi, J, T at every point `z_points` and at
        the origin `(0,0)`.

        Random Variables
        ----------------
        ai ~ N(0,s)
            There are `N` such real-valued variables which are iid following a normal distribution. We use `cp.random.normal(size=(B, N))`.
        Wi ~ pA
            There are `N` such complex-valued variables which are iid following a log-distribution on the annulus. We use `u = cp.random.random(size=(B, N))` together with `k = K_MIN * (K_MAX / K_MIN) ** u` for the moduli and `cp.random.uniform(0., 2. * cp.pi, (B, N))` for the angles.
        gamma_i ~ Unif(0,2pi)
            There are `N` such real-valued variables which are iid following a uniform distribution on the interval `[0,2pi]`. We use `cp.random.uniform(0., 2. * cp.pi, (B, N))`.

        Parameters
        ----------
        xz, yz : 1-D array-like of length n_z  (real coordinates of z-points)

        Returns  (all on the cupy/numpy device that cp points to)
        -------
        phi_z : (B, n_z)   H_z  : (B, n_z)   Ep_z : (B, n_z)   Em_z : (B, n_z)
        phi_0 : (B,)        H_0  : (B,)        Ep_0 : (B,)        Em_0 : (B,)
        """
        if seed is not None:
            cp.random.seed(seed)

        B, N = batch_size, self.N

        # Momentum sampling: log-uniform |k|, uniform angle
        u = cp.random.random(size=(B,N))
        k = self.k_min * (self.k_max / self.k_min) ** u
        angles = cp.random.uniform(0., 2. * cp.pi, (B, N))
        gamma = cp.random.uniform(0., 2. * cp.pi, (B, N))
        a = cp.random.normal(size=(B, N))
        
        # use regulated distribution:
        regulator = cp.exp(-self.epsilon * k) # (B, N)
        
        W  = k * cp.exp(1j * angles)    # (B, N)
        Wb  = k * cp.exp(-1j * angles)  # (B, N)

        inv_sqN = 1.0 / cp.sqrt(N)

        # ──────────── at the origin  (args = gamma) ──────────────────────────────
        phi_0 = inv_sqN * cp.sum(a * cp.cos(gamma), axis=1)                # (B,)
        J_0   = - inv_sqN * cp.sum(a * W * cp.sin(gamma), axis=1)          # (B,)
        T_0   = J_0 * J_0                                                  # (B,)

        # ──────────── at each z-point ─────────────────────────────────────────────
        # args[b, i, j] = kx[b,i]*xz[j] + ky[b,i]*yz[j] + gamma[b,i]
        args = (W[:, :, None] * z_points[None, None, :] + Wb[:, :, None] * z_points[None, None, :] + gamma[:, :, None]) # (B, N, n_z)

        phi_z = inv_sqN * cp.sum(regulator[:, :, None] * a[:, :, None] * cp.cos(args), axis=1)                   # (B, n_z)
        J_z   = - inv_sqN * cp.sum(regulator[:, :, None] * a[:, :, None] * W[:, :, None] * cp.sin(args), axis=1) # (B, n_z)
        T_z = cp.sum(regulator[:, :, None] * a[:, :, None] * W[:, :, None] * cp.sin(args), axis=1) * cp.sum(a[:, :, None] * W[:, :, None] * cp.sin(args), axis=1) / N # (B, n_z)

        return phi_0, phi_z, J_0, J_z, T_0, T_z

# ╔══════════════════════════════════════════════════════════════════════╗
# ║  BetaGamma CLASS                                                     ║
# ╚══════════════════════════════════════════════════════════════════════╝

class BetaGamma:
    """
    Monte-Carlo estimator for betagamma OPE verification.

    Parameters
    ----------
    N      : int   – number of sine/cosine modes
    k_min  : float – lower IR cutoff for |W|
    k_max  : float – upper UV cutoff for |W|
    """
    
    def __init__(self, N: int = 1, k_min: float = 1e-3, k_max: float = 10.0, epsilon: float = 0.1):
        self.N     = N
        self.k_min = k_min
        self.k_max = k_max
        self.epsilon = epsilon

        if k_min == 0:
            raise ValueError("k_min cannot be null")

    # ------------------------------------------------------------------
    #  CORE FIELD SAMPLER
    # ------------------------------------------------------------------

    def _get_batches(self, batch_size: int, z_points, seed=None):
        """
        Draw `batch_size` random realizations of the N-mode field and
        evaluate phi, J, T at every point `z_points` and at
        the origin `(0,0)`.

        Random Variables
        ----------------
        ai ~ N(0,s)
            There are `N` such real-valued variables which are iid following a normal distribution. We use `cp.random.normal(size=(B, N))`.
        bi ~ N(0,s)
            There are `N` such real-valued variables which are iid following a normal distribution. We use `cp.random.normal(size=(B, N))`.
        Wi ~ pA
            There are `N` such complex-valued variables which are iid following a log-distribution on the annulus. We use `u = cp.random.random(size=(B, N))` together with `k = K_MIN * (K_MAX / K_MIN) ** u` for the moduli and `cp.random.uniform(0., 2. * cp.pi, (B, N))` for the angles.

        Parameters
        ----------
        z_points : 1-D array-like of length n_z

        Returns  (all on the cupy/numpy device that cp points to)
        -------
        beta_0: (B,)
        beta_z: (B, n_z)
        gamma_0: (B,)
        d_beta_z: (B, n_z)
        d_gamma_z: (B, n_z)
        J_0: (B,)
        J_z: (B, n_z)
        T_0: (B,)
        T_z: (B, n_z)
        """
        if seed is not None:
            cp.random.seed(seed)

        B, N = batch_size, self.N

        # Momentum sampling: log-uniform |k|, uniform angle, normal a & b
        u = cp.random.random(size=(B,N))
        k = self.k_min * (self.k_max / self.k_min) ** u
        angles = cp.random.uniform(0., 2. * cp.pi, (B, N))
        a = cp.random.normal(size=(B, N))
        b = cp.random.normal(size=(B, N))
        
        # use regulated distribution:
        # regulator = cp.exp(-self.epsilon * k) # (B, N)
        regulator_prod = cp.exp(-self.epsilon * cp.sum(k, axis=1)) # (B,)
        if cp.mean(regulator_prod) == 0.0:
            regulator_prod = cp.ones(B)
        else:
            regulator_prod = regulator_prod / cp.mean(regulator_prod)
        
        W  = k * cp.exp(1j * angles)    # (B, N)
        Wb  = k * cp.exp(-1j * angles)  # (B, N)

        uv_prefactor = cp.sqrt(2*k)*cp.exp(1j*angles/2) # (B, N)

        inv_sqN = 1.0 / cp.sqrt(N)

        # ──────────── at the origin  (args = gamma) ──────────────────────────────
        u_0 = uv_prefactor
        beta_0 = inv_sqN * cp.sum(b * u_0, axis=1)               # (B,)
        gamma_0 = inv_sqN * cp.sum(a * u_0, axis=1)              # (B,)
        d_beta_0 = - inv_sqN * 1j * cp.sum(W * a * u_0, axis=1)  # (B,)
        d_gamma_0 = inv_sqN * 1j * cp.sum(W * b * u_0, axis=1)   # (B,)
        J_0   = beta_0 * gamma_0                                 # (B,)
        T_0   = (beta_0 * d_gamma_0 - gamma_0 * d_beta_0) / 2    # (B,)

        # ──────────── at each z-point ─────────────────────────────────────────────
        # args[b, i, j] = kx[b,i]*xz[j] + ky[b,i]*yz[j] + gamma[b,i]
        args = W[:, :, None] * z_points[None, None, :] + Wb[:, :, None] * cp.conjugate(z_points[None, None, :]) # (B, N, n_z)

        # we sampled using the log-distribution for k
        # if epsilon != 0, the regulator term changes that distribution
        # we sample from it by doing f(k)*exp(-e*k) / mean(exp(-e*k))
        u_z = uv_prefactor[:,:,None] * cp.cos(args)                             # (B, N, n_z)
        v_z = 1j * uv_prefactor[:,:,None] * cp.sin(args)                        # (B, N, n_z)

        # beta_z    = -inv_sqN * cp.sum(regulator[:, :, None] * (a[:, :, None] * v_z - b[:, :, None] * u_z), axis=1) / np.mean(regulator)            # (B, n_z)
        # # gamma_z   = inv_sqN * cp.sum(regulator[:, :, None] * (a[:, :, None] * u_z + b[:, :, None] * v_z), axis=1) / np.mean(regulator)             # (B, n_z)
        # d_beta_z  = - inv_sqN * 1j * cp.sum(regulator[:, :, None] * W[:,:,None] * (a[:, :, None] * u_z - b[:, :, None] * v_z), axis=1) / np.mean(regulator)  # (B, n_z)
        # d_gamma_z = inv_sqN * 1j * cp.sum(regulator[:, :, None] * W[:,:,None] * (a[:, :, None] * v_z + b[:, :, None] * u_z), axis=1) / np.mean(regulator)    # (B, n_z)

        d_beta_z  = - inv_sqN * 1j * cp.sum(W[:,:,None] * (a[:, :, None] * u_z - b[:, :, None] * v_z), axis=1)  # (B, n_z)
        d_gamma_z = inv_sqN * 1j * cp.sum(W[:,:,None] * (a[:, :, None] * v_z + b[:, :, None] * u_z), axis=1)   # (B, n_z)

        beta_z = -inv_sqN * cp.sum(a[:, :, None] * v_z - b[:, :, None] * u_z, axis=1)        # (B, n_z)
        gamma_z = inv_sqN * cp.sum(a[:, :, None] * u_z + b[:, :, None] * v_z, axis=1)         # (B, n_z)
        J_z = beta_z * gamma_z
        # # J_z = beta_z * gamma_z_unreg
        T_z = (beta_z * d_gamma_z - gamma_z * d_beta_z) / 2    # (B, n_z)
        # # T gives weird results.


        return beta_0, beta_z, gamma_0, d_beta_z, d_gamma_z, J_0, J_z, T_0, T_z, regulator_prod

    # ------------------------------------------------------------------
    #  OPE CHECK 2pt functions
    # ------------------------------------------------------------------

    def check_2pt(self, z_points, n_batches: int = 200, batch_size: int = 500, desc="Computing 2pt functions"):
        """
        Estimate  <β(z)γ(0)>, <∂γ(z)β(0)>, <∂β(z)γ(0)>, <J(z)β(0)>, <J(z)γ(0)>, <T(z)β(0)>, <T(z)γ(0)>, <J(z)J(0)>, <T(z)T(0)>  for each z in `z_points`.

        Returns
        -------
        mean  : float   (9, n_z)   – Abs[ <β(z)γ(0)>, <∂γ(z)β(0)>, <∂β(z)γ(0)>, <J(z)β(0)>, <J(z)γ(0)>, <T(z)β(0)>, <T(z)γ(0)>, <J(z)J(0)>, <T(z)T(0)> ]
        err   : float   (9, n_z)   – standard error of the mean
        """
        z_cp = cp.asarray(z_points, dtype=cp.complex128) # GPU copy used inside estimator
        # A = cp.empty((n_batches, 9, len(z_cp)), dtype=cp.complex128)
        
        # # save monte carlo values for each batch and estimate error
        # for b in tqdm(range(n_batches), desc=desc, leave=True):
        #     beta_0, beta_z, gamma_0, d_beta_z, d_gamma_z, J_0, J_z, T_0, T_z, reg = self._get_batches(batch_size, z_cp, seed=b*self.N)
        #     A[b,0] = cp.mean(beta_z * gamma_0[:, None] * reg[:,None], axis=0)
        #     A[b,1] = cp.mean(d_gamma_z * beta_0[:, None] * reg[:,None], axis=0)
        #     A[b,2] = cp.mean(d_beta_z * gamma_0[:, None] * reg[:,None], axis=0)
        #     A[b,3] = cp.mean(J_z * beta_0[:, None] * reg[:,None], axis=0)
        #     A[b,4] = cp.mean(J_z * gamma_0[:, None] * reg[:,None], axis=0)
        #     A[b,5] = cp.mean(beta_z * T_0[:, None] * reg[:,None], axis=0)
        #     A[b,6] = cp.mean(T_z * gamma_0[:, None] * reg[:,None], axis=0)
        #     A[b,7] = cp.mean(J_z * J_0[:, None] * reg[:,None], axis=0)
        #     A[b,8] = cp.mean(T_z * T_0[:, None] * reg[:,None], axis=0)

        # mean = cp.mean(A, axis=0)
        # err  = cp.abs(cp.std(A, axis=0, ddof=1) / cp.sqrt(n_batches)) # (6, n_z)
        # return _to_numpy(mean), _to_numpy(err)

        mean = cp.zeros((9, len(z_cp)), dtype=cp.complex128)
        M2   = cp.zeros((9, len(z_cp)), dtype=cp.float64)
        count = 0

        # save monte carlo values for each batch and estimate error
        for b in tqdm(range(n_batches), desc=desc, leave=True):
            beta_0, beta_z, gamma_0, d_beta_z, d_gamma_z, J_0, J_z, T_0, T_z, reg = self._get_batches(batch_size, z_cp, seed=b*self.N)

            batch = cp.empty((9, len(z_cp)), dtype=cp.complex128)

            batch[0] = cp.mean(beta_z * gamma_0[:, None] * reg[:,None], axis=0)
            batch[1] = cp.mean(d_gamma_z * beta_0[:, None] * reg[:,None], axis=0)
            batch[2] = cp.mean(d_beta_z * gamma_0[:, None] * reg[:,None], axis=0)
            batch[3] = cp.mean(J_z * beta_0[:, None] * reg[:,None], axis=0)
            batch[4] = cp.mean(J_z * gamma_0[:, None] * reg[:,None], axis=0)
            batch[5] = cp.mean(beta_z * T_0[:, None] * reg[:,None], axis=0)
            batch[6] = cp.mean(T_z * gamma_0[:, None] * reg[:,None], axis=0)
            batch[7] = cp.mean(J_z * J_0[:, None] * reg[:,None], axis=0)
            batch[8] = cp.mean(T_z * T_0[:, None] * reg[:,None], axis=0)

            count += 1
            delta = batch - mean
            mean += delta / count
            delta2 = batch - mean
            M2 += (delta * cp.conj(delta2)).real

        variance = M2 / (count - 1)             # sample variance
        err = cp.sqrt(variance / count)        # standard error of the mean

        return _to_numpy(mean), _to_numpy(err)

    # ------------------------------------------------------------------
    #  CONVENIENCE: run all checks and produce a diagnostic figure
    # ------------------------------------------------------------------

    def plot_2pt(self, n_z: int = 30, z_min: complex = 1e-1, z_max: complex = 5,
                n_batches: int = 200, batch_size: int = 500):
        """
        Run all OPE checks along the provided sets of points and produce
        a nine-panel diagnostic figure.

        Parameters
        ----------
        n_z        : number of z-points (log-spaced between z_min and z_max)
        z_min/max  : spatial range (should satisfy r_min << 1/z_max and
                     r_max >> 1/z_min for the MC to be in the right regime)
        n_batches  : number of independent MC batches
        batch_size : samples per batch

        Returns
        -------
        fig : matplotlib Figure
        results : dict  with all raw data
        """

        z_points = np.linspace(np.real(z_min), np.real(z_max), n_z) + 1j * np.linspace(np.imag(z_min), np.imag(z_max), n_z)
        r_points = np.abs(z_points)

        print(f"\n{'='*60}")
        print(f"  beta gamma OPE verification  |  N = {self.N:,}")
        print(f"  k ∈ [{self.k_min:.2g}, {self.k_max:.2g}]  |"
              f"  {n_batches} batches × {batch_size} samples")
        print(f"{'='*60}")

        # ────────────────────────── Load data or recalculate ──────────────────────────────────────
        path = f'data/betagamma_N={self.N}_KMIN={self.k_min}_KMAX={self.k_max}_samples={n_batches*batch_size:.2e}_e={self.epsilon}.npz'
        mean, err = load_2pt_data(self, path, z_points, n_batches, batch_size)
        
        mean = np.abs(mean)

        # ── Figure ──────────────────────────────────────────────────────
        fig, axes = plt.subplots(3, 3, figsize=(12, 9))
        epsilon_string = rf"$\epsilon={self.epsilon}$, " if self.epsilon>0 else ""
        fig.suptitle(rf"$\beta\gamma$ 2pt functions  (N={self.N}, " + epsilon_string + f"{n_batches}×{batch_size} MC samples, " + rf"$\Lambda_{{\mathrm{{IR}}}}={self.k_min}$, $\Lambda_{{\mathrm{{UV}}}}={self.k_max}$)", fontsize=13)
        
        # Panel 1 – <β(z)γ(0)>
        ax = axes[0,0]
        ax.errorbar(r_points, mean[0], yerr=err[0], fmt='o', ms=1, color='C0',
                    ecolor='C0', alpha=0.8, label=rf'MC: $|\langle\beta(z)\gamma(0)\rangle|$')
        ax.plot(r_points, np.abs(exact_betagamma(r_points, self.k_min, self.k_max, self.epsilon)), label=rf'exact: $|\langle\beta(z)\gamma(0)\rangle|$', linewidth=1, color='black')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle\beta(z)\gamma(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 2 –  <∂γ(z)β(0)>
        ax = axes[0,1]
        ax.errorbar(r_points, mean[1], yerr=err[1], fmt='o', ms=1, color='C1',
                    ecolor='C1', alpha=0.8, label=rf'MC: $|\langle \partial\gamma(z)\beta(0) \rangle|$')
        ax.plot(r_points, np.abs(exact_dgammabeta(r_points, self.k_min, self.k_max, self.epsilon)), label=rf'exact: $|\langle \partial\gamma(z)\beta(0) \rangle|$', linewidth=1, color='black')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle \partial\gamma(z)\beta(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 3 – <∂β(z)γ(0)>
        ax = axes[0,2]
        ax.errorbar(r_points, mean[2], yerr=err[2], fmt='o', ms=1, color='C2',
                    ecolor='C2', alpha=0.8, label=rf'MC: $|\langle \partial\beta(z)\gamma(0) \rangle|$')
        ax.plot(r_points, np.abs(-exact_dgammabeta(r_points, self.k_min, self.k_max, self.epsilon)), label=rf'exact: $|\langle \partial\beta(z)\gamma(0) \rangle|$', linewidth=1, color='black')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle \partial\beta(z)\gamma(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 4 – <J(z)β(0)>
        ax = axes[1,0]
        ax.errorbar(r_points, mean[3], yerr=err[3], fmt='o', ms=1, color='C3',
                    ecolor='C3', alpha=0.8, label=rf'MC: $|\langle J(z)\beta(0) \rangle|$')
        ax.axhline(0, color='k', ls='--', label=rf'exact: $|\langle J(z)\beta(0) \rangle|$')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle J(z)\beta(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 5 – <J(z)γ(0)>
        ax = axes[1,1]
        ax.errorbar(r_points, mean[4], yerr=err[4], fmt='o', ms=1, color='C4',
                    ecolor='C4', alpha=0.8, label=rf'MC: $|\langle J(z)\gamma(0) \rangle|$')
        ax.axhline(0, color='k', ls='--', label=rf'exact: $|\langle J(z)\gamma(0) \rangle|$')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle J(z)\gamma(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 6 – <T(z)β(0)>
        ax = axes[1,2]
        ax.errorbar(r_points, mean[5], yerr=err[5], fmt='o', ms=1, color='C5',
                    ecolor='C5', alpha=0.8, label=rf'MC: $|\langle T(z)\beta(0) \rangle|$')
        # ax.axhline(0, color='k', ls='--', label=rf'exact: $|\langle T(z)J(0) \rangle|$')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle T(z)\beta(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 7 – <T(z)γ(0)>
        ax = axes[2,0]
        ax.errorbar(r_points, mean[6], yerr=err[6], fmt='o', ms=1, color='C6',
                    ecolor='C6', alpha=0.8, label=rf'MC: $|\langle T(z)\gamma(0) \rangle|$')
        # ax.axhline(0, color='k', ls='--', label=rf'exact: $|\langle T(z)J(0) \rangle|$')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle T(z)\gamma(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 8 – <J(z)J(0)>
        ax = axes[2,1]
        ax.errorbar(r_points, mean[7], yerr=err[7], fmt='o', ms=1, color='C7',
                    ecolor='C7', alpha=0.8, label=rf'MC: $|\langle J(z)J(0) \rangle|$')
        # ax.axhline(0, color='k', ls='--', label=rf'exact: $|\langle T(z)J(0) \rangle|$')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle J(z)J(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 9 – <T(z)T(0)>
        ax = axes[2,2]
        ax.errorbar(r_points, mean[8], yerr=err[8], fmt='o', ms=1, color='C8',
                    ecolor='C8', alpha=0.8, label=rf'MC: $|\langle T(z)T(0) \rangle|$')
        # ax.axhline(0, color='k', ls='--', label=rf'exact: $|\langle T(z)J(0) \rangle|$')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle T(z)T(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig("betagamma_opes.pdf", dpi=300, bbox_inches="tight")
        plt.show()

        return fig

    def plot_dgammabeta_change_N(self, N_min: int = 1, N_max: int = 100, N_delta:int = 10, n_z: int = 30, z_min: complex = 1e-1, z_max: complex = 5, n_batches: int = 200, batch_size: int = 500):
        """
        Run TT OPE and compare to exact results for different N.

        Parameters
        ----------
        n_z        : number of z-points (log-spaced between z_min and z_max)
        z_min/max  : spatial range (should satisfy r_min << 1/z_max and
                     r_max >> 1/z_min for the MC to be in the right regime)
        n_batches  : number of independent MC batches
        batch_size : samples per batch

        Returns
        -------
        fig : matplotlib Figure
        """

        z_points = np.linspace(np.real(z_min), np.real(z_max), n_z) + 1j * np.linspace(np.imag(z_min), np.imag(z_max), n_z)
        r_points = np.abs(z_points)

        # ── Figure ──────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 8))
        epsilon_string = rf"$\epsilon={self.epsilon}$, " if self.epsilon>0 else ""
        fig.suptitle(rf"$\widehat{{\mathfrak{{su}}(2)}}_k$ TT 2pt functions (${N_min} \leq N \leq {N_max}$, " + epsilon_string + rf"$\Lambda_{{\mathrm{{IR}}}}={self.k_min}$, $\Lambda_{{\mathrm{{UV}}}}={self.k_max}$, " + f"{n_batches}×{batch_size} MC samples)", fontsize=13)
        
        for i, N in enumerate(range(N_min, N_max+1, N_delta)):
            self.N = N

            # ────────────────────────────────────────────────────────────────
            path = f'data/betagamma_N={self.N}_KMIN={self.k_min}_KMAX={self.k_max}_samples={n_batches*batch_size:.2e}_e={self.epsilon}.npz'
            mean, err = load_2pt_data(self, path, z_points, n_batches, batch_size)
            
            mean = np.abs(mean)

            ax.errorbar(r_points, mean[1], yerr=err[1], fmt='o', ms=1, color=f'C{i}',
                        ecolor=f'C{i}', alpha=0.8, label=rf'MC: $N={N}$')
            # ax.plot(r_points, np.abs(exact_TT(r_points, self.k_min, self.k_max, self.epsilon, self.N)), linewidth=1, color='black')
            ax.set_xlabel(r'$|z|$')
            ax.set_title(rf'$|\langle T(z)T(0) \rangle|$')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig("betagamma_dgammabeta_ope_N.pdf", dpi=300, bbox_inches="tight")
        plt.show()

        return fig

    def plot_dgammabeta_change_UV(self, UV_min: int = 1, UV_max: int = 100, UV_num:int = 10, n_z: int = 30, z_min: complex = 1e-1, z_max: complex = 5,
                n_batches: int = 200, batch_size: int = 500):
        """
        Run TT OPE and compare to exact results for different K_MAX (on a logscale).

        Parameters
        ----------
        n_z        : number of z-points (log-spaced between z_min and z_max)
        z_min/max  : spatial range (should satisfy r_min << 1/z_max and
                     r_max >> 1/z_min for the MC to be in the right regime)
        n_batches  : number of independent MC batches
        batch_size : samples per batch

        Returns
        -------
        fig : matplotlib Figure
        """

        z_points = np.linspace(np.real(z_min), np.real(z_max), n_z) + 1j * np.linspace(np.imag(z_min), np.imag(z_max), n_z)
        r_points = np.abs(z_points)

        # ── Figure ──────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 8))
        epsilon_string = rf"$\epsilon={self.epsilon}$, " if self.epsilon>0 else ""
        fig.suptitle(rf"$d\gamma(z)\beta(0)$  ($N={self.N}$, " + epsilon_string +
                    rf"{n_batches}×{batch_size} MC samples, $\Lambda_{{\mathrm{{IR}}}}={self.k_min}$, ${UV_min} \leq \Lambda_{{\mathrm{{UV}}}} \leq {UV_max}$)", fontsize=13)
        
        UV_values = np.logspace(UV_min, UV_max+1, UV_num)
        for i, UV in enumerate(UV_values):
            self.k_max = UV

            # ────────────────────────────────────────────────────────────────
            path = f'data/betagamma_N={self.N}_KMIN={self.k_min}_KMAX={self.k_max}_samples={n_batches*batch_size:.2e}_e={self.epsilon}.npz'
            mean, err = load_2pt_data(self, path, z_points, n_batches, batch_size)

            mean = np.abs(mean)

            ax.errorbar(r_points, mean[2], yerr=err[2], fmt='o', ms=1, color=f'C{i}',
                        ecolor=f'C{i}', alpha=0.8, label=rf'MC: $\Lambda_{{\mathrm{{UV}}}}={UV}$')
            ax.plot(r_points, np.abs(exact_TT(r_points, self.k_min, self.k_max, self.epsilon, self.N)), linewidth=1, color='black')
            ax.set_xlabel(r'$|z|$')
            ax.set_title(rf'$|\langle d\gamma(z)beta(0) \rangle|$')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig("betagamma_dgammabeta_ope_UV.pdf", dpi=300, bbox_inches="tight")
        plt.show()

        return fig

class WZWSU2:
    """
    Monte-Carlo estimator for betagamma OPE verification.

    Parameters
    ----------
    N      : int   – number of sine/cosine modes
    k      : int   – WZW level
    k_min  : float – lower IR cutoff for |W|
    k_max  : float – upper UV cutoff for |W|
    """

    def __init__(self, k:int = 1, N: int = 1, k_min: float = 1e-3, k_max: float = 10.0, epsilon: float = 0.1, regulator = None):
        self.N     = N
        self.k_min = k_min
        self.k_max = k_max
        self.epsilon = epsilon
        self.k = k

        if regulator is None:
            self.regulator = regulator_ben
        else:
            self.regulator = regulator

        if k_min == 0:
            raise ValueError("k_min cannot be null")

    # ------------------------------------------------------------------
    #  CORE FIELD SAMPLER
    # ------------------------------------------------------------------
    
    def _get_batches(self, batch_size: int, z_points, seed=None):
        """
        Draw `batch_size` random realizations of the N-mode field and
        evaluate phi, J, T at every point `z_points` and at
        the origin `(0,0)`.

        Random Variables
        ----------------
        ai, bi, ci ~ N(0,s)
            There are `N` such real-valued variables which are iid following a normal distribution. We use `cp.random.normal(size=(B, N))`.
        Wi ~ pA
            There are `N` such complex-valued variables which are iid following a log-distribution on the annulus. We use `u = cp.random.random(size=(B, N))` together with `k = K_MIN * (K_MAX / K_MIN) ** u` for the moduli and `cp.random.uniform(0., 2. * cp.pi, (B, N))` for the angles.
        gamma_i ~ Unif(0,2pi)
            There are `N` such real-valued variables which are iid following a uniform distribution on the interval `[0,2pi]`. We use `cp.random.uniform(0., 2. * cp.pi, (B, N))`.

        Parameters
        ----------
        z_points : 1-D array-like of length n_z

        Returns  (all on the cupy/numpy device that cp points to)
        -------
        phi_z : (B, n_z)   H_z  : (B, n_z)   Ep_z : (B, n_z)   Em_z : (B, n_z)
        phi_0 : (B,)        H_0  : (B,)        Ep_0 : (B,)        Em_0 : (B,)
        """
        if seed is not None:
            cp.random.seed(seed)

        B, N = batch_size, self.N

        # Momentum sampling: log-uniform |k|, uniform angle, normal a & b
        u = cp.random.random(size=(B,N))
        k = self.k_min * (self.k_max / self.k_min) ** u
        angles = cp.random.uniform(0., 2. * cp.pi, (B, N))
        gamma = cp.random.uniform(0., 2. * cp.pi, (B, N))
        a = cp.random.normal(size=(B, N))
        b = cp.random.normal(size=(B, N))
        c = cp.random.normal(size=(B, N))
        
        # use regulated distribution:
        # regulator = cp.exp(-self.epsilon * k) # (B, N)
        regulator_prod = self.regulator(k) # cp.exp(-self.epsilon * cp.sum(k, axis=1)) # (B,)
        if cp.mean(regulator_prod) == 0.0:
            regulator_prod = cp.ones(B)
        else:
            regulator_prod = regulator_prod / cp.mean(regulator_prod)
        
        W  = k * cp.exp(1j * angles)    # (B, N)
        Wb  = k * cp.exp(-1j * angles)  # (B, N)

        uv_prefactor = cp.sqrt(2*k)*cp.exp(1j*angles/2) # (B, N)

        inv_sqN = 1.0 / cp.sqrt(N)

        # ──────────── at the origin  (args = gamma) ──────────────────────────────
        u_0 = uv_prefactor
        e_0 = inv_sqN * cp.sum(b * u_0, axis=1)                     # (B,)
        gamma_0 = inv_sqN * cp.sum(a * u_0, axis=1)                 # (B,)
        d_gamma_0 = inv_sqN * 1j * cp.sum(W * b * u_0, axis=1)      # (B,)
        d_phi_0 = - inv_sqN * cp.sum(W * c * cp.sin(gamma), axis=1) # (B,)

        h_0 = 1j * cp.sqrt(2*(self.k + 2)) * d_phi_0 + 2 * gamma_0 * e_0
        f_0 = - 1j * cp.sqrt(2*(self.k + 2)) * d_phi_0 * gamma_0 - self.k * d_gamma_0 - gamma_0 * gamma_0 * e_0
        T_0   = (h_0 * h_0 / 2 + 2 * e_0 * f_0) / (2*(self.k+1))    # (B,)

        # ──────────── at each z-point ─────────────────────────────────────────────
        # args[b, i, j] = kx[b,i]*xz[j] + ky[b,i]*yz[j] + gamma[b,i]
        args = W[:, :, None] * z_points[None, None, :] + Wb[:, :, None] * cp.conjugate(z_points[None, None, :]) # (B, N, n_z)

        # we sampled using the log-distribution for k
        # if epsilon != 0, the regulator term changes that distribution
        # we sample from it by doing f(k)*exp(-e*k) / mean(exp(-e*k))
        u_z = uv_prefactor[:,:,None] * cp.cos(args)                             # (B, N, n_z)
        v_z = 1j * uv_prefactor[:,:,None] * cp.sin(args)                        # (B, N, n_z)

        # e_z    = - inv_sqN * cp.sum(regulator[:, :, None] * (a[:, :, None] * v_z - b[:, :, None] * u_z), axis=1) / np.mean(regulator)  # (B, n_z)
        # d_phi_z = - inv_sqN * cp.sum(regulator[:, :, None] * c[:, :, None] * W[:,:,None] * cp.sin(args + gamma[:,:,None]), axis=1) / np.mean(regulator)
        # gamma_z_unreg   = inv_sqN * cp.sum(a[:, :, None] * u_z + b[:, :, None] * v_z, axis=1)  # (B, n_z)
        # d_gamma_z = inv_sqN * 1j * cp.sum(regulator[:, :, None] * W[:,:,None] * (a[:, :, None] * v_z + b[:, :, None] * u_z), axis=1) / np.mean(regulator)    # (B, n_z)

        # e_z_unreg = -inv_sqN * cp.sum(a[:, :, None] * v_z - b[:, :, None] * u_z, axis=1)  # (B, n_z)
        # d_phi_z_unreg = - inv_sqN * cp.sum(c[:, :, None] * W[:,:,None] * cp.sin(args + gamma[:,:,None]), axis=1)
        # h_z_unreg = 1j * cp.sqrt(2*(2+self.k)) * d_phi_z_unreg + 2 * gamma_z_unreg * e_z_unreg
        # d_gamma_z_unreg = inv_sqN * 1j * cp.sum(W[:,:,None] * (a[:, :, None] * v_z + b[:, :, None] * u_z), axis=1)   # (B, n_z)
        # f_z_unreg = - 1j * cp.sqrt(2*(2+self.k)) * d_phi_z_unreg * gamma_z_unreg - self.k * d_gamma_z_unreg - e_z_unreg * gamma_z_unreg * gamma_z_unreg

        gamma_z   = inv_sqN * cp.sum(a[:, :, None] * u_z + b[:, :, None] * v_z, axis=1)  # (B, n_z)
        e_z = -inv_sqN * cp.sum(a[:, :, None] * v_z - b[:, :, None] * u_z, axis=1)  # (B, n_z)
        d_phi_z = - inv_sqN * cp.sum(c[:, :, None] * W[:,:,None] * cp.sin(args + gamma[:,:,None]), axis=1)
        h_z = 1j * cp.sqrt(2*(2+self.k)) * d_phi_z + 2 * gamma_z * e_z
        d_gamma_z = inv_sqN * 1j * cp.sum(W[:,:,None] * (a[:, :, None] * v_z + b[:, :, None] * u_z), axis=1)   # (B, n_z)
        f_z = - 1j * cp.sqrt(2*(2+self.k)) * d_phi_z * gamma_z - self.k * d_gamma_z - e_z * gamma_z * gamma_z

        h_z = 1j * cp.sqrt(2*(2+self.k)) * d_phi_z + 2 * gamma_z * e_z
        f_z = - 1j * cp.sqrt(2*(2+self.k)) * d_phi_z * gamma_z - self.k * d_gamma_z - e_z * gamma_z * gamma_z
        
        # ADD T_z
        T_z = (h_z * h_z / 2 + 2 * e_z * f_z) / (2*(self.k+1))

        return e_z, h_0, h_z, f_0, f_z, T_0, T_z, regulator_prod

    # ------------------------------------------------------------------
    #  OPE CHECK 2pt functions
    # ------------------------------------------------------------------
    
    def check_2pt(self, z_points, n_batches: int = 200, batch_size: int = 500, desc="Computing 2pt functions"):
        """
        Estimate  <h(z)h(0)>, <e(z)f(0)>, <e(z)T(0)>, <h(z)T(0)>, <f(z)T(0)>, <T(z)T(0)> for each z in `z_points`.

        Returns
        -------
        mean  : float   (9, n_z)   – Abs[ <h(z)h(0)>, <e(z)f(0)>, <e(z)T(0)>, <h(z)T(0)>, <f(z)T(0)>, <T(z)T(0)> ]
        err   : float   (9, n_z)   – standard error of the mean
        """
        z_cp = cp.asarray(z_points, dtype=cp.complex128) # GPU copy used inside estimator

        mean = cp.zeros((6, len(z_cp)), dtype=cp.complex128)
        M2   = cp.zeros((6, len(z_cp)), dtype=cp.float64)
        count = 0

        # save monte carlo values for each batch and estimate error
        for b in tqdm(range(n_batches), desc=desc, leave=True):
            e_z, h_0, h_z, f_0, f_z, T_0, T_z, reg = self._get_batches(batch_size, z_cp, seed=b*self.N*self.k)

            batch = cp.empty((6, len(z_cp)), dtype=cp.complex128)

            batch[0] = cp.mean(h_z * h_0[:, None] * reg[:, None], axis=0)
            batch[1] = cp.mean(e_z * f_0[:, None] * reg[:, None], axis=0)
            batch[2] = cp.mean(e_z * T_0[:, None] * reg[:, None], axis=0)
            batch[3] = cp.mean(h_z * T_0[:, None] * reg[:, None], axis=0)
            batch[4] = cp.mean(f_z * T_0[:, None] * reg[:, None], axis=0)
            batch[5] = cp.mean(T_z * T_0[:, None] * reg[:, None], axis=0)

            count += 1
            delta = batch - mean
            mean += delta / count
            delta2 = batch - mean
            M2 += (delta * cp.conj(delta2)).real

        variance = M2 / (count - 1)             # sample variance
        err = cp.sqrt(variance / count)        # standard error of the mean

        return _to_numpy(mean), _to_numpy(err)

    # ------------------------------------------------------------------
    #  CONVENIENCE: run all checks and produce a diagnostic figure
    # ------------------------------------------------------------------

    def plot_2pt(self, n_z: int = 30, z_min: complex = 1e-1, z_max: complex = 5,
                n_batches: int = 200, batch_size: int = 500):
        """
        Run all OPE checks along the provided sets of points and produce
        a nine-panel diagnostic figure.

        Parameters
        ----------
        n_z        : number of z-points (log-spaced between z_min and z_max)
        z_min/max  : spatial range (should satisfy r_min << 1/z_max and
                     r_max >> 1/z_min for the MC to be in the right regime)
        n_batches  : number of independent MC batches
        batch_size : samples per batch

        Returns
        -------
        fig : matplotlib Figure
        results : dict  with all raw data
        """

        z_points = np.linspace(np.real(z_min), np.real(z_max), n_z) + 1j * np.linspace(np.imag(z_min), np.imag(z_max), n_z)
        zp_smooth = np.linspace(np.real(z_min), np.real(z_max), 200) + 1j * np.linspace(np.imag(z_min), np.imag(z_max), 200)
        r_points = np.abs(z_points)
        rp_smooth = np.abs(zp_smooth)

        print(f"\n{'='*60}")
        print(f"  beta gamma OPE verification  |  N = {self.N:,}")
        print(f"  k ∈ [{self.k_min:.2g}, {self.k_max:.2g}]  |"
              f"  {n_batches} batches × {batch_size} samples")
        print(f"{'='*60}")

        # ────────────────────────────────────────────────────────────────
        path = f'data/WZW_su2_N={self.N}_k={self.k}_KMIN={self.k_min}_KMAX={self.k_max}_samples={n_batches*batch_size:.2e}_e={self.epsilon}.npz'
        mean, err = load_2pt_data(self, path, z_points, n_batches, batch_size)

        mean = np.abs(mean) # type: ignore

        # ── Figure ──────────────────────────────────────────────────────
        fig, axes = plt.subplots(2, 3, figsize=(12, 6))
        epsilon_string = rf"$\epsilon={self.epsilon}$, " if self.epsilon>0 else ""
        fig.suptitle(rf"$\widehat{{\mathfrak{{su}}(2)}}_k$ 2pt functions  (N={self.N}, $k={self.k}$, " + epsilon_string + rf"$\Lambda_{{\mathrm{{IR}}}}={self.k_min}$, $\Lambda_{{\mathrm{{UV}}}}={self.k_max}$, " + f"{n_batches}×{batch_size} MC samples)", fontsize=13)

        # <e(z)T(0)>, <h(z)T(0)>, <f(z)T(0)>, <T(z)T(0)>
        
        # Panel 1 – <h(z)h(0)>
        ax = axes[0,0]
        ax.errorbar(r_points, mean[0], yerr=err[0], fmt='o', ms=1, color='C0',
                    ecolor='C0', alpha=0.8, label=rf'MC: $|\langle h(z)h(0)\rangle|$')
        # ax.plot(rp_smooth, np.abs(exact_hh(rp_smooth, self.k_min, self.k_max, self.epsilon, self.N, self.k)), label=rf'exact: $|\langle h(z)h(0)\rangle|$', linewidth=1, color='black')
        # add_fit_to_plot(2, r_points, mean[0], err[0], ax)
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle h(z)h(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 2 –  <e(z)f(0)>
        ax = axes[0,1]
        ax.errorbar(r_points, mean[1], yerr=err[1], fmt='o', ms=1, color='C1',
                    ecolor='C1', alpha=0.8, label=rf'MC: $|\langle e(z)f(0) \rangle|$')
        # ax.plot(rp_smooth, np.abs(exact_ef(rp_smooth, self.k_min, self.k_max, self.epsilon, self.N, self.k)), label=rf'exact: $|\langle e(z)f(0) \rangle|$', linewidth=1, color='black')
        # add_fit_to_plot(2, r_points, mean[1], err[1], ax)
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle e(z)f(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 3 – <e(z)T(0)>
        ax = axes[0,2]
        ax.errorbar(r_points, mean[2], yerr=err[2], fmt='o', ms=1, color='C2',
                    ecolor='C2', alpha=0.8, label=rf'MC: $|\langle e(z)T(0) \rangle|$')
        # ax.plot(rp_smooth, np.abs(exact_TT(rp_smooth, self.k_min, self.k_max, self.epsilon, self.N)), label=rf'exact: $|\langle T(z)T(0) \rangle|$', linewidth=1, color='black')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle e(z)T(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 4 – <h(z)T(0)>
        ax = axes[1,0]
        ax.errorbar(r_points, mean[3], yerr=err[3], fmt='o', ms=1, color='C3',
                    ecolor='C3', alpha=0.8, label=rf'MC: $|\langle h(z)T(0) \rangle|$')
        # ax.plot(rp_smooth, np.abs(exact_Jphi(rp_smooth, self.k_min, self.k_max, self.epsilon)), label=rf'exact: $|\langle J(z)\phi(0) \rangle|$', linewidth=1, color='black')
        # add_fit_to_plot(2, r_points, mean[3], err[3], ax)
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle h(z)T(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 5 – <f(z)T(0)>
        ax = axes[1,1]
        ax.errorbar(r_points, mean[4], yerr=err[4], fmt='o', ms=1, color='C4',
                    ecolor='C4', alpha=0.8, label=rf'MC: $|\langle f(z)T(0) \rangle|$')
        # ax.axhline(0, color='k', ls='--', label=rf'exact: $|\langle J(z)\gamma(0) \rangle|$')
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle f(z)T(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # Panel 6 – <T(z)T(0)>
        ax = axes[1,2]
        ax.errorbar(r_points, mean[5], yerr=err[5], fmt='o', ms=1, color='C5',
                    ecolor='C5', alpha=0.8, label=rf'MC: $|\langle T(z)T(0) \rangle|$')
        # ax.axhline(0, color='k', ls='--', label=rf'exact: $|\langle T(z)J(0) \rangle|$')
        # add_fit_to_plot(4, r_points, mean[5], err[5], ax)
        ax.set_xlabel(r'$|z|$')
        ax.set_title(rf'$|\langle T(z)T(0) \rangle|$')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig("WZW_su2_opes.pdf", dpi=300, bbox_inches="tight")
        plt.show()

        return fig

    def plot_TT_change_N(self, N_min: int = 1, N_max: int = 100, N_delta:int = 10, n_z: int = 30, z_min: complex = 1e-1, z_max: complex = 5,
                n_batches: int = 200, batch_size: int = 500):
        """
        Run TT OPE and compare to exact results for different N.

        Parameters
        ----------
        n_z        : number of z-points (log-spaced between z_min and z_max)
        z_min/max  : spatial range (should satisfy r_min << 1/z_max and
                     r_max >> 1/z_min for the MC to be in the right regime)
        n_batches  : number of independent MC batches
        batch_size : samples per batch

        Returns
        -------
        fig : matplotlib Figure
        """

        z_points = np.linspace(np.real(z_min), np.real(z_max), n_z) + 1j * np.linspace(np.imag(z_min), np.imag(z_max), n_z)
        r_points = np.abs(z_points)

        # ── Figure ──────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 8))
        epsilon_string = rf"$\epsilon={self.epsilon}$, " if self.epsilon>0 else ""
        fig.suptitle(rf"$\widehat{{\mathfrak{{su}}(2)}}_k$ TT 2pt functions (${N_min} \leq N \leq {N_max}$, $k={self.k}$, " + epsilon_string + rf"$\Lambda_{{\mathrm{{IR}}}}={self.k_min}$, $\Lambda_{{\mathrm{{UV}}}}={self.k_max}$, " + f"{n_batches}×{batch_size} MC samples)", fontsize=13)
        
        for i, N in enumerate(range(N_min, N_max+1, N_delta)):
            self.N = N

            # ────────────────────────────────────────────────────────────────
            path = f'data/WZW_su2_N={self.N}_k={self.k}_KMIN={self.k_min}_KMAX={self.k_max}_samples={n_batches*batch_size:.2e}_e={self.epsilon}.npz'
            mean, err = load_2pt_data(self, path, z_points, n_batches, batch_size)
            
            mean = np.abs(mean)

            ax.errorbar(r_points, mean[2], yerr=err[2], fmt='o', ms=1, color=f'C{i}',
                        ecolor=f'C{i}', alpha=0.8, label=rf'MC: $N={N}$')
            # ax.plot(r_points, np.abs(exact_TT(r_points, self.k_min, self.k_max, self.epsilon, self.N)), linewidth=1, color='black')
            ax.set_xlabel(r'$|z|$')
            ax.set_title(rf'$|\langle T(z)T(0) \rangle|$')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        plt.savefig("WZW_su2_TT_ope_N.pdf", dpi=300, bbox_inches="tight")
        plt.show()

        return fig


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  ENTRY POINT                                                         ║
# ╚══════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    # ── Hyper-parameters ────────────────────────────────────────────────
    N          = 1_000          # number of cosine modes
    K_MIN      = 1e-3       # IR momentum cutoff (sets long-distance behaviour)
    K_MAX      = 1e2        # UV momentum cutoff (should be >> 1/z_min below)
    N_BATCHES  = 1_000    # independent MC batches  (more → smaller error bars)
    BATCH_SIZE = 1_000    # samples per batch
    Z_POINTS   = 100        # number of z evaluation points
    Z_MIN      = 1e-1       # closest point to the origin
    Z_MAX      = 1          # farthest point
    # EPSILON    = 1e-3        # Annulus integral regulator
    # ────────────────────────────────────────────────────────────────────


    model = WZWSU2(N=N, k_min=K_MIN, k_max=K_MAX, epsilon=EPSILON, k=5, regulator=regulator_pietro)

    fig = model.plot_2pt(
        n_z=Z_POINTS, z_min=Z_MIN, z_max=Z_MAX,
        n_batches=N_BATCHES, batch_size=BATCH_SIZE,
    )

    # fig = model.plot_dgammabeta_change_UV(UV_min=1, UV_max=5, UV_num=4, n_z=Z_POINTS, z_min=Z_MIN, z_max=Z_MAX, n_batches=N_BATCHES, batch_size=BATCH_SIZE,)