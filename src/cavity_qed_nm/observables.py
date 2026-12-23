"""Phase-space and quantum-information observables for single/two-mode states.

Obeys ``CONVENTIONS.md``:
- Quadratures: ``x = (a + a^dag) / sqrt(2)``, ``p = -i (a - a^dag) / sqrt(2)``.
- ``alpha = (x + i p) / sqrt(2)``, ``d^2 alpha = 0.5 * dx * dp``.
- Single-mode Wigner function in ``(x, p)``:
  ``W(x, p) = (1/pi) * Tr[rho * D(alpha) (-1)^{a^dag a} D^dag(alpha)]``.
- Wigner negativity volume: ``N_W = iint |W(x, p)| dx dp - 1``.
"""

from __future__ import annotations

import math

import numpy as np
from beartype import beartype
from jaxtyping import Complex, Float, jaxtyped
from scipy.special import eval_genlaguerre

from cavity_qed_nm.constants import assert_real_residual
from cavity_qed_nm.model import annihilation_op


@jaxtyped(typechecker=beartype)
def wigner_from_density_matrix(
    rho: Complex[np.ndarray, "d d"],
    x_grid: Float[np.ndarray, " nx"],
    p_grid: Float[np.ndarray, " np"],
) -> Float[np.ndarray, "nx np"]:
    """Compute single-mode Wigner function ``W(x, p)`` from a Fock density matrix.

    Uses the exact displaced-parity matrix elements (Cahill & Glauber 1969):

    .. math::

        [\\hat{D}(\\alpha)(-1)^{\\hat{n}}\\hat{D}^\\dagger(\\alpha)]_{m,n}
        = (-1)^m \\sqrt{\\frac{m!}{n!}} (2\\alpha^*)^{n-m} e^{-2|\\alpha|^2}
          L_m^{(n-m)}(4|\\alpha|^2), \\qquad n \\ge m,

    which avoids matrix-exponential truncation artifacts at large ``|alpha|``.

    Parameters
    ----------
    rho : np.ndarray
        Single-mode density matrix in Fock basis, shape ``(d, d)``.
    x_grid : np.ndarray
        Position quadrature grid, shape ``(nx,)``.
    p_grid : np.ndarray
        Momentum quadrature grid, shape ``(np,)``.

    Returns
    -------
    np.ndarray
        Real Wigner function values on ``(nx, np)`` with ``indexing="ij"``.
    """
    dim = rho.shape[0]
    xx, pp = np.meshgrid(x_grid, p_grid, indexing="ij")
    alpha = (xx + 1j * pp) / np.sqrt(2.0)
    two_alpha_conj = 2.0 * np.conj(alpha)
    abs2_4 = 4.0 * (alpha.real**2 + alpha.imag**2)
    gauss = np.exp(-0.5 * abs2_4) / np.pi

    w_out = np.zeros(xx.shape, dtype=np.float64)
    # Precompute powers of (2 * alpha^*) up to dim - 1.
    powers = [np.ones(xx.shape, dtype=np.complex128)]
    for _k in range(1, dim):
        powers.append(powers[-1] * two_alpha_conj)

    log_fact = [math.lgamma(n + 1) for n in range(dim)]

    for m in range(dim):
        sign_m = -1.0 if (m % 2 == 1) else 1.0
        diag_val = rho[m, m]
        if abs(diag_val) > 1e-16:
            lag = eval_genlaguerre(m, 0, abs2_4)
            w_out += (
                float(assert_real_residual(np.asarray(diag_val), name="rho_diag")) * sign_m * lag
            )
        for n in range(m + 1, dim):
            elem = rho[n, m]  # Tr(rho P) sums rho[n, m] * P[m, n] + c.c.
            if abs(elem) <= 1e-16:
                continue
            k = n - m
            pref = sign_m * math.exp(0.5 * (log_fact[m] - log_fact[n]))
            lag = eval_genlaguerre(m, k, abs2_4)
            p_mn = pref * lag * powers[k]
            w_out += 2.0 * (elem * p_mn).real

    return np.asarray(w_out * gauss, dtype=np.float64)


@jaxtyped(typechecker=beartype)
def wigner_negativity_volume(
    w_grid: Float[np.ndarray, "nx np"],
    x_grid: Float[np.ndarray, " nx"],
    p_grid: Float[np.ndarray, " np"],
) -> float:
    """Compute Wigner negativity volume ``N_W = iint |W(x, p)| dx dp - 1``."""
    int_p = np.trapezoid(np.abs(w_grid), p_grid, axis=1)
    total = float(np.trapezoid(int_p, x_grid, axis=0))
    return max(0.0, total - 1.0)


@jaxtyped(typechecker=beartype)
def wigner_integral(
    w_grid: Float[np.ndarray, "nx np"],
    x_grid: Float[np.ndarray, " nx"],
    p_grid: Float[np.ndarray, " np"],
) -> float:
    """Compute ``iint W(x, p) dx dp`` (should be ``1.0`` for a well-resolved grid)."""
    int_p = np.trapezoid(w_grid, p_grid, axis=1)
    return float(np.trapezoid(int_p, x_grid, axis=0))


@jaxtyped(typechecker=beartype)
def purity(rho: Complex[np.ndarray, "d d"]) -> float:
    """Compute state purity ``Tr(rho^2)``."""
    return float(assert_real_residual(np.trace(rho @ rho), name="purity"))


@jaxtyped(typechecker=beartype)
def mean_photon_number(rho: Complex[np.ndarray, "d d"]) -> float:
    """Compute single-mode mean photon number ``<a^dag a>``."""
    a = annihilation_op(rho.shape[0])
    n_op = a.T @ a
    return float(assert_real_residual(np.trace(rho @ n_op), name="mean_photon_number"))


@jaxtyped(typechecker=beartype)
def fock_logarithmic_negativity(
    rho_two_mode: Complex[np.ndarray, "d2 d2"],
    d_local: int,
) -> float:
    """Compute exact two-mode logarithmic negativity ``E_N = log2 ||rho^{T_B}||_1``."""
    tensor = rho_two_mode.reshape(d_local, d_local, d_local, d_local)
    # Partial transpose on mode B (axes 1 and 3 swapped).
    rho_pt = tensor.transpose(0, 3, 2, 1).reshape(d_local * d_local, d_local * d_local)
    rho_pt = 0.5 * (rho_pt + rho_pt.conj().T)
    eigvals = np.linalg.eigvalsh(rho_pt)
    trace_norm = float(np.sum(np.abs(eigvals)))
    return float(max(0.0, np.log2(max(trace_norm, 1.0))))
