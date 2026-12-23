"""Thermofield purification and TEDOPA star-to-chain mapping.

Follows de Vega & Bañuls, PRL 114, 240401 (2015) and ``CONVENTIONS.md``:
- Effective spectral densities:
  ``J_1(omega) = J(omega)[1 + n(omega)]`` (emission, positive chain energies)
  ``J_2(omega) = J(omega) n(omega)`` (absorption, negative chain energies)
- Monic orthogonal polynomials via discretized Stieltjes procedure with
  composite Gauss–Legendre quadrature on ``[0, omega_max]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from beartype import beartype
from jaxtyping import Float, jaxtyped
from numpy.polynomial.legendre import leggauss

from cavity_qed_nm.config import BathConfig
from cavity_qed_nm.model import effective_thermal_spectral_densities


@dataclass(frozen=True)
class TedopaChain:
    """Coefficients of a single 1D nearest-neighbor TEDOPA bosonic chain.

    .. math::

        \\hat{H}_{\\text{chain}} = \\kappa_0 \\hat{A}_S (\\hat{c}_0 + \\hat{c}_0^\\dagger)
                                   + s \\sum_{n=0}^{M-1} \\alpha_n \\hat{c}_n^\\dagger \\hat{c}_n
                                   + s \\sum_{n=0}^{M-2} t_n (\\hat{c}_n^\\dagger \\hat{c}_{n+1} + \\text{h.c.}),

    where ``s = +1`` for Chain 1 (emission) and ``s = -1`` for Chain 2 (absorption).

    Attributes
    ----------
    kappa_0 : float
        System–chain coupling ``sqrt(int J_nu(omega) domega)``.
    on_site : np.ndarray
        On-site frequencies ``alpha_n`` (unsigned, always in ``[0, omega_max]``), shape ``(M,)``.
    hopping : np.ndarray
        Nearest-neighbor hoppings ``t_n = sqrt(beta_{n+1})`` (unsigned), shape ``(M - 1,)``.
    beta : np.ndarray
        Stieltjes recurrence coefficients ``beta_n``, shape ``(M,)`` (``beta[0] = rho_0^2``).
    energy_sign : int
        ``+1`` for Chain 1 (emission) and ``-1`` for Chain 2 (absorption).
    """

    kappa_0: float
    on_site: Float[np.ndarray, " m"]
    hopping: Float[np.ndarray, " m_minus_1"]
    beta: Float[np.ndarray, " m"]
    energy_sign: int

    @property
    def length(self) -> int:
        """Number of discrete chain modes ``M``."""
        return int(self.on_site.shape[0])


@dataclass(frozen=True)
class ThermofieldTedopaMapping:
    """Pair of purified TEDOPA chains representing a finite-temperature bath."""

    chain1: TedopaChain
    chain2: TedopaChain | None

    @property
    def is_zero_temperature(self) -> bool:
        """True when Chain 2 is absent (``kappa_0^(2) == 0``)."""
        return self.chain2 is None


@beartype
def lieb_robinson_chain_length(omega_max: float, t_max: float) -> int:
    """Estimate minimum TEDOPA chain length ``M > omega_max * t_max / 2``."""
    if omega_max <= 0.0 or t_max <= 0.0:
        raise ValueError("omega_max and t_max must be positive.")
    return int(np.floor(0.5 * omega_max * t_max)) + 1


def _composite_gauss_legendre(
    omega_max: float,
    n_total: int,
    *,
    panel_order: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Build composite Gauss–Legendre nodes and weights on ``[0, omega_max]``."""
    n_panels = max(1, int(np.ceil(n_total / panel_order)))
    edges = np.linspace(0.0, omega_max, n_panels + 1)
    ref_x, ref_w = leggauss(panel_order)
    nodes_list = []
    weights_list = []
    for i in range(n_panels):
        a, b = edges[i], edges[i + 1]
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        nodes_list.append(mid + half * ref_x)
        weights_list.append(half * ref_w)
    return np.concatenate(nodes_list), np.concatenate(weights_list)


@jaxtyped(typechecker=beartype)
def stieltjes_chain_coefficients(
    omega: Float[np.ndarray, " n"],
    measure_weights: Float[np.ndarray, " n"],
    chain_length: int,
    *,
    energy_sign: int = 1,
) -> TedopaChain:
    """Compute TEDOPA chain coefficients via the discretized Stieltjes procedure.

    Uses the weighted inner product ``<f, g> = sum_k f(omega_k) g(omega_k) w_k``
    with ``w_k = J_nu(omega_k) * domega_k`` and three-term recurrence for monic
    orthogonal polynomials:

    .. math::

        \\pi_{n+1}(\\omega) = (\\omega - \\alpha_n)\\pi_n(\\omega) - \\beta_n\\pi_{n-1}(\\omega).

    Reorthogonalizes against all prior basis vectors in the orthonormal basis
    ``q_n = pi_n / ||pi_n||`` (equivalent to Lanczos with full reorthogonalization)
    to maintain machine precision for large ``chain_length``.

    Parameters
    ----------
    omega : np.ndarray
        Positive frequency quadrature nodes on ``[0, omega_max]``, shape ``(n,)``.
    measure_weights : np.ndarray
        Positive measure weights ``J_nu(omega_k) * domega_k``, shape ``(n,)``.
    chain_length : int
        Desired chain length ``M >= 2``.
    energy_sign : int, optional
        ``+1`` for emission chain, ``-1`` for absorption chain.

    Returns
    -------
    TedopaChain
        Coupling ``kappa_0``, on-site energies ``alpha_n``, hoppings ``t_n``, and ``beta_n``.
    """
    if chain_length < 2:
        raise ValueError(f"chain_length must be >= 2, got {chain_length}.")
    if energy_sign not in (1, -1):
        raise ValueError(f"energy_sign must be +1 or -1, got {energy_sign}.")
    if np.any(measure_weights < 0.0):
        raise ValueError("measure_weights must be non-negative.")

    total_weight = float(np.sum(measure_weights))
    if total_weight == 0.0:
        return TedopaChain(
            kappa_0=0.0,
            on_site=np.zeros(chain_length, dtype=np.float64),
            hopping=np.zeros(chain_length - 1, dtype=np.float64),
            beta=np.zeros(chain_length, dtype=np.float64),
            energy_sign=energy_sign,
        )

    sqrt_w = np.sqrt(measure_weights)
    q_basis = np.zeros((chain_length, omega.shape[0]), dtype=np.float64)
    alpha = np.zeros(chain_length, dtype=np.float64)
    beta = np.zeros(chain_length, dtype=np.float64)

    kappa_0 = np.sqrt(total_weight)
    beta[0] = total_weight
    q_basis[0] = sqrt_w / kappa_0

    for n in range(chain_length):
        r = omega * q_basis[n]
        a_n = float(np.dot(q_basis[n], r))
        alpha[n] = a_n
        if n == chain_length - 1:
            break
        r = r - a_n * q_basis[n]
        if n > 0:
            r = r - np.sqrt(beta[n]) * q_basis[n - 1]
        # Full reorthogonalization (two passes of modified Gram–Schmidt) for stability.
        for _ in range(2):
            proj = q_basis[: n + 1] @ r
            r = r - proj @ q_basis[: n + 1]
        norm_r = float(np.linalg.norm(r))
        beta[n + 1] = norm_r * norm_r
        if norm_r < 1e-15:
            break
        q_basis[n + 1] = r / norm_r

    hopping = np.sqrt(np.maximum(0.0, beta[1:]))
    return TedopaChain(
        kappa_0=float(kappa_0),
        on_site=alpha,
        hopping=hopping,
        beta=beta,
        energy_sign=energy_sign,
    )


@beartype
def build_thermofield_tedopa(
    bath: BathConfig,
    chain_length: int,
) -> ThermofieldTedopaMapping:
    """Build purified thermofield TEDOPA chains for a structured thermal bath.

    Parameters
    ----------
    bath : BathConfig
        Bath spectral density and temperature parameters.
    chain_length : int
        Number of sites ``M`` per chain.

    Returns
    -------
    ThermofieldTedopaMapping
        ``chain1`` (always present, ``energy_sign=+1``) and ``chain2``
        (``None`` when ``bath.temperature == 0`` or ``alpha == 0``, otherwise ``energy_sign=-1``).
    """
    omega, domega = _composite_gauss_legendre(bath.omega_max, bath.n_quad_grid)
    j1, j2 = effective_thermal_spectral_densities(omega, bath)
    chain1 = stieltjes_chain_coefficients(omega, j1 * domega, chain_length, energy_sign=1)
    if bath.temperature == 0.0 or bath.alpha == 0.0:
        return ThermofieldTedopaMapping(chain1=chain1, chain2=None)
    chain2 = stieltjes_chain_coefficients(omega, j2 * domega, chain_length, energy_sign=-1)
    return ThermofieldTedopaMapping(chain1=chain1, chain2=chain2)
