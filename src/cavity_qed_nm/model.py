"""Physical model builders: bosonic Hamiltonian and structured spectral density.

Follows ``CONVENTIONS.md`` (``hbar = k_B = 1``, ``[x_j, p_k] = i delta_jk``).
"""

from __future__ import annotations

import numpy as np
from beartype import beartype
from jaxtyping import Complex, Float, jaxtyped

from cavity_qed_nm.config import BathConfig, SystemConfig


@jaxtyped(typechecker=beartype)
def spectral_density(
    omega: Float[np.ndarray, " n"],
    bath: BathConfig,
) -> Float[np.ndarray, " n"]:
    """Evaluate the Ohmic-family spectral density with exponential cutoff.

    .. math::

        J(\\omega) = \\alpha \\omega \\left(\\frac{\\omega}{\\omega_c}\\right)^{s-1}
                     e^{-\\omega/\\omega_c}

    for ``0 < omega <= omega_max``, and ``0`` otherwise.

    Parameters
    ----------
    omega : np.ndarray
        Angular frequencies (internal units), shape ``(n,)``.
    bath : BathConfig
        Bath configuration containing ``alpha``, ``omega_c``, ``ohmicity``,
        and ``omega_max``.

    Returns
    -------
    np.ndarray
        Spectral density values ``J(omega) >= 0``, shape ``(n,)``.
    """
    out = np.zeros_like(omega, dtype=np.float64)
    mask = (omega > 0.0) & (omega <= bath.omega_max)
    w = omega[mask]
    out[mask] = (
        bath.alpha * w * np.power(w / bath.omega_c, bath.ohmicity - 1.0) * np.exp(-w / bath.omega_c)
    )
    return out


@jaxtyped(typechecker=beartype)
def bose_einstein(
    omega: Float[np.ndarray, " n"],
    temperature: float,
) -> Float[np.ndarray, " n"]:
    """Compute the Bose–Einstein thermal occupation ``n(omega) = 1 / (exp(omega/T) - 1)``.

    Handles ``temperature == 0`` exactly (returns zeros) and avoids overflow
    for large ``omega / T``.

    Parameters
    ----------
    omega : np.ndarray
        Positive angular frequencies (internal units), shape ``(n,)``.
    temperature : float
        Bath temperature ``T >= 0`` (internal energy units, ``k_B = 1``).

    Returns
    -------
    np.ndarray
        Thermal occupation numbers, shape ``(n,)``.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0, got {temperature}.")
    if temperature == 0.0:
        return np.zeros_like(omega, dtype=np.float64)
    out = np.zeros_like(omega, dtype=np.float64)
    pos = omega > 0.0
    x = omega[pos] / temperature
    # For x > 700 exp(x) overflows float64 and n(x) < 1e-304.
    safe = x < 700.0
    vals = np.zeros_like(x)
    vals[safe] = 1.0 / np.expm1(x[safe])
    out[pos] = vals
    return out


@jaxtyped(typechecker=beartype)
def effective_thermal_spectral_densities(
    omega: Float[np.ndarray, " n"],
    bath: BathConfig,
) -> tuple[Float[np.ndarray, " n"], Float[np.ndarray, " n"]]:
    """Compute thermofield effective spectral densities ``(J_1, J_2)``.

    .. math::

        J_1(\\omega) = J(\\omega)[1 + n(\\omega)], \\qquad
        J_2(\\omega) = J(\\omega)\\,n(\\omega).

    At ``omega -> 0`` for Ohmic baths (``s = 1``), ``J(omega) * n(omega)`` has
    the finite limit ``alpha * T``; we evaluate ``x / expm1(x)`` directly to
    prevent ``0 * inf`` cancellation.

    Parameters
    ----------
    omega : np.ndarray
        Angular frequencies on ``[0, omega_max]``, shape ``(n,)``.
    bath : BathConfig
        Bath configuration.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Emission ``J_1(omega)`` and absorption ``J_2(omega)`` spectral densities.
    """
    j_base = spectral_density(omega, bath)
    if bath.temperature == 0.0:
        return j_base, np.zeros_like(j_base)

    t = bath.temperature
    j2 = np.zeros_like(omega, dtype=np.float64)
    pos = (omega > 0.0) & (omega <= bath.omega_max)
    w = omega[pos]
    x = w / t
    # J(w) * n(w) = alpha * (w/w_c)^(s-1) * exp(-w/w_c) * T * (x / expm1(x)).
    prefactor = (
        bath.alpha * np.power(w / bath.omega_c, bath.ohmicity - 1.0) * np.exp(-w / bath.omega_c)
    )
    x_over_expm1 = np.zeros_like(x)
    small = x < 1e-6
    mid = (~small) & (x < 700.0)
    x_over_expm1[small] = 1.0 - 0.5 * x[small] + (x[small] ** 2) / 12.0
    x_over_expm1[mid] = x[mid] / np.expm1(x[mid])
    j2[pos] = prefactor * t * x_over_expm1

    # Handle exact omega == 0 limit smoothly for Ohmic baths.
    zero = omega == 0.0
    if np.any(zero):
        if abs(bath.ohmicity - 1.0) < 1e-14:
            j2[zero] = bath.alpha * t
        elif bath.ohmicity > 1.0:
            j2[zero] = 0.0

    j1 = j_base + j2
    return j1, j2


@jaxtyped(typechecker=beartype)
def system_quadratic_matrix(system: SystemConfig) -> Float[np.ndarray, "dim dim"]:
    """Construct the symmetric Hamiltonian matrix ``H_R`` for ``H_quad = 1/2 R^T H_R R``.

    Ordering is ``R = (x_1, p_1, ..., x_N, p_N)^T``.
    Includes bare frequencies ``omega_j``, coherent hopping ``J_jk``,
    single-mode squeezing ``g_j``, and two-mode squeezing ``lambda_jk``.
    Kerr terms ``chi_j`` are non-quadratic and excluded here.

    Parameters
    ----------
    system : SystemConfig
        System Hamiltonian configuration.

    Returns
    -------
    np.ndarray
        Real symmetric matrix ``H_R`` of shape ``(2*N, 2*N)``.
    """
    n = system.n_modes
    h_r = np.zeros((2 * n, 2 * n), dtype=np.float64)
    for j in range(n):
        w = system.frequencies[j]
        g = system.single_mode_squeezing[j]
        h_r[2 * j, 2 * j] = w + g
        h_r[2 * j + 1, 2 * j + 1] = w - g
    for j in range(n):
        for k in range(j + 1, n):
            jj = system.hopping[j][k]
            ll = system.two_mode_squeezing[j][k]
            h_r[2 * j, 2 * k] = jj + ll
            h_r[2 * k, 2 * j] = jj + ll
            h_r[2 * j + 1, 2 * k + 1] = jj - ll
            h_r[2 * k + 1, 2 * j + 1] = jj - ll
    return h_r


@jaxtyped(typechecker=beartype)
def coupling_quadrature_vector(system: SystemConfig) -> Float[np.ndarray, " dim"]:
    """Return quadrature coupling vector ``c_R`` such that ``A_S = c_R^T R``.

    Maps ``A_S = sum_j c_j x_j`` into ``(x_1, p_1, ..., x_N, p_N)`` ordering.
    """
    n = system.n_modes
    c_r = np.zeros(2 * n, dtype=np.float64)
    for j, c in enumerate(system.bath_coupling):
        c_r[2 * j] = c
    return c_r


@jaxtyped(typechecker=beartype)
def annihilation_op(dim: int) -> Float[np.ndarray, "d d"]:
    """Return truncated Fock-space annihilation operator ``a`` of dimension ``dim``."""
    if dim < 2:
        raise ValueError(f"Fock cutoff dim must be >= 2, got {dim}.")
    return np.diag(np.sqrt(np.arange(1, dim, dtype=np.float64)), k=1)


@jaxtyped(typechecker=beartype)
def quadrature_ops(dim: int) -> tuple[Float[np.ndarray, "d d"], Complex[np.ndarray, "d d"]]:
    """Return single-mode quadrature operators ``(x, p)`` satisfying ``[x, p] = i``."""
    a = annihilation_op(dim)
    adag = a.T
    x = (a + adag) / np.sqrt(2.0)
    p = -1j * (a - adag) / np.sqrt(2.0)
    return x, p


@jaxtyped(typechecker=beartype)
def single_mode_kerr_hamiltonian(
    omega: float,
    g_squeeze: float,
    chi: float,
    dim: int,
) -> Float[np.ndarray, "d d"]:
    """Build local single-mode Hamiltonian in the truncated Fock basis.

    .. math::

        \\hat{H}_j = \\omega_j \\hat{a}_j^\\dagger \\hat{a}_j
                     + \\frac{g_j}{2}(\\hat{a}_j^2 + \\hat{a}_j^{\\dagger 2})
                     + \\frac{\\chi_j}{2} \\hat{a}_j^\\dagger \\hat{a}_j^\\dagger \\hat{a}_j \\hat{a}_j.
    """
    a = annihilation_op(dim)
    adag = a.T
    n_op = adag @ a
    h = omega * n_op
    if g_squeeze != 0.0:
        h = h + 0.5 * g_squeeze * (a @ a + adag @ adag)
    if chi != 0.0:
        h = h + 0.5 * chi * (adag @ adag @ a @ a)
    return np.asarray(h, dtype=np.float64)


@jaxtyped(typechecker=beartype)
def pair_interaction_hamiltonian(
    j_hop: float,
    lam_tms: float,
    dim1: int,
    dim2: int,
) -> Float[np.ndarray, "d12 d12"]:
    """Build two-mode quadratic interaction ``J (a1^dag a2 + h.c.) + lambda (a1 a2 + h.c.)``."""
    a1 = annihilation_op(dim1)
    a2 = annihilation_op(dim2)
    a1d = a1.T
    a2d = a2.T
    h = np.zeros((dim1 * dim2, dim1 * dim2), dtype=np.float64)
    if j_hop != 0.0:
        h = h + j_hop * (np.kron(a1d, a2) + np.kron(a1, a2d))
    if lam_tms != 0.0:
        h = h + lam_tms * (np.kron(a1, a2) + np.kron(a1d, a2d))
    return np.asarray(h, dtype=np.float64)
