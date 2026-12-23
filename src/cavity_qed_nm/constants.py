"""Fundamental internal constants and symplectic structure helpers.

All modules obey ``CONVENTIONS.md``:
- Natural units: ``HBAR = 1.0``, ``K_B = 1.0``.
- Quadrature ordering: ``R = (x_1, p_1, ..., x_N, p_N)^T``.
- Commutators: ``[R_j, R_k] = i * Omega_{jk}`` with
  ``Omega = bigoplus_j [[0, 1], [-1, 0]]``.
"""

from __future__ import annotations

import numpy as np
from beartype import beartype
from jaxtyping import Float, jaxtyped

HBAR: float = 1.0
K_B: float = 1.0
COMPLEX_IMAG_TOL: float = 1e-12


@jaxtyped(typechecker=beartype)
def symplectic_form(n_modes: int) -> Float[np.ndarray, "dim dim"]:
    """Return the canonical ``(2*n_modes, 2*n_modes)`` symplectic form ``Omega``.

    Parameters
    ----------
    n_modes : int
        Number of bosonic modes (must be >= 1).

    Returns
    -------
    np.ndarray
        Real antisymmetric matrix ``Omega`` of shape ``(2 * n_modes, 2 * n_modes)``
        in ``(x_1, p_1, ..., x_N, p_N)`` ordering, satisfying
        ``Omega @ Omega = -I``.
    """
    if n_modes < 1:
        raise ValueError(f"n_modes must be >= 1, got {n_modes}.")
    omega_1 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
    return np.kron(np.eye(n_modes, dtype=np.float64), omega_1)


@jaxtyped(typechecker=beartype)
def assert_real_residual(
    values: np.ndarray | np.generic | complex | float,
    *,
    tol: float = COMPLEX_IMAG_TOL,
    name: str = "value",
) -> Float[np.ndarray, ...]:
    """Assert negligible imaginary part and return the real view as float64.

    Parameters
    ----------
    values : np.ndarray | np.generic | complex | float
        Real or complex array/scalar expected to be real within ``tol``.
    tol : float, optional
        Maximum allowed ``abs(imag)`` residual (internal units).
    name : str, optional
        Label used in the raised ``ValueError`` message.

    Returns
    -------
    np.ndarray
        Real ``float64`` array with identical shape.
    """
    arr = np.asarray(values)
    if np.iscomplexobj(arr):
        max_imag = float(np.max(np.abs(arr.imag))) if arr.size else 0.0
        if max_imag > tol:
            raise ValueError(
                f"{name} has non-negligible imaginary residual: "
                f"max|imag| = {max_imag:.3e} > tol = {tol:.3e}."
            )
        return np.asarray(arr.real, dtype=np.float64)
    return np.asarray(arr, dtype=np.float64)
