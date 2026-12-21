"""Explicit exact-rational CPU backend selection for amplitude elimination.

The default remains Python Fraction. Native GMP rationals are an opt-in
storage/arithmetic implementation, not a floating approximation or a changed
neural law. Select once at command entry, before constructing any reducers.
"""
from fractions import Fraction
import importlib.metadata


def select(name="fraction"):
    import circuit_moments
    import moment_circuit
    if name == "fraction":
        constructor, version = Fraction, None
    elif name == "gmpy2":
        import gmpy2
        constructor, version = gmpy2.mpq, importlib.metadata.version("gmpy2")
    else:
        raise ValueError("Choose fraction or gmpy2")
    # These two new evaluator modules own all elimination coefficients.
    # Frozen readout construction and the original reference stay untouched.
    circuit_moments.F = constructor
    moment_circuit.F = constructor
    return {"backend": name, "version": version, "arithmetic": "exact rational", "CPU_only": True}
