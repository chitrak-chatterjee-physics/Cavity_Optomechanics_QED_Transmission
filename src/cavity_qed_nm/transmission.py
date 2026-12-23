"""Input–output scattering matrices and transmission spectra for optomechanics & QED.

Implements:
- Linearized two-sided optical scattering ``S_11(omega)``, ``S_21(omega)``,
  transmission ``T(omega) = |S_21(omega)|^2``, and reflection ``R(omega) = |S_11(omega)|^2``.
- Analytical RWA Optomechanically Induced Transparency (OMIT) benchmark.
- Structured mechanical-bath self-energy ``Sigma_B(omega)`` via Cauchy principal value
  (non-Markovian optical-spring shift and non-Lorentzian sidebands).
- Exact driven Kerr-cavity QED steady state, ``g^(2)(0)`` photon blockade, and
  quantum-regression linear-response transmission spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from beartype import beartype
from jaxtyping import Complex, Float, jaxtyped

from cavity_qed_nm.config import BathConfig
from cavity_qed_nm.constants import assert_real_residual
from cavity_qed_nm.model import annihilation_op, spectral_density
from cavity_qed_nm.optomechanics import (
    KerrCavityConfig,
    OptomechanicsConfig,
    StabilityReport,
    check_optomechanics_stability,
    linearized_drift_matrix,
)


@dataclass(frozen=True)
class TransmissionSpectrum:
    """Frequency-domain scattering and transmission results."""

    omega: Float[np.ndarray, " n"]
    s11: Complex[np.ndarray, " n"]
    s21: Complex[np.ndarray, " n"]
    transmission: Float[np.ndarray, " n"]
    reflection: Float[np.ndarray, " n"]
    stability: StabilityReport | None = None


@dataclass(frozen=True)
class KerrSteadyStateResult:
    """Exact Fock-space steady state and photon statistics for a driven Kerr cavity."""

    rho_ss: Complex[np.ndarray, "d d"]
    alpha_ss: complex
    mean_photon_number: float
    g2_zero: float


@jaxtyped(typechecker=beartype)
def bath_self_energy(
    omega: Float[np.ndarray, " n"],
    bath: BathConfig,
    *,
    eps_reg: float = 1e-6,
) -> Complex[np.ndarray, " n"]:
    """Compute one-sided structured mechanical bath self-energy ``Sigma_B(omega)``.

    .. math::

        \\Sigma_B(\\omega) = \\mathcal{P}\\!\\int_0^{\\omega_{\\max}} d\\omega'\\,
                            \\frac{J(\\omega')}{\\omega - \\omega'} - i\\pi J(\\omega),

    evaluated via Lorentzian-regularized quadrature
    ``1 / (omega - omega' + i * eps_reg)`` with exact imaginary part
    ``-pi * J(omega)``.
    """
    if eps_reg <= 0.0:
        raise ValueError(f"eps_reg must be > 0, got {eps_reg}.")
    w_grid = np.linspace(0.0, bath.omega_max, bath.n_quad_grid)
    dw = w_grid[1] - w_grid[0]
    j_grid = spectral_density(w_grid, bath)
    # Composite trapezoidal weights.
    trap_w = np.full_like(w_grid, dw)
    trap_w[0] *= 0.5
    trap_w[-1] *= 0.5

    diff = omega[:, None] - w_grid[None, :]
    re_kernel = diff / (diff**2 + eps_reg**2)
    re_part = re_kernel @ (j_grid * trap_w)
    im_part = -np.pi * spectral_density(omega, bath)
    return np.asarray(re_part + 1j * im_part, dtype=np.complex128)


@jaxtyped(typechecker=beartype)
def omit_analytic_transmission(
    omega: Float[np.ndarray, " n"],
    config: OptomechanicsConfig,
    detuning_eff: float,
    g_eff: float,
) -> TransmissionSpectrum:
    """Evaluate exact RWA analytical Optomechanically Induced Transparency (OMIT)."""
    k = config.kappa_total
    k1, k2 = config.kappa_1, config.kappa_2
    mech_denom = 0.5 * config.gamma_m - 1j * (omega - config.omega_m)
    chi_aa = np.zeros(omega.shape[0], dtype=np.complex128)
    safe = np.abs(mech_denom) > 0.0
    if np.any(safe):
        denom = 0.5 * k - 1j * (omega[safe] - detuning_eff) + (g_eff**2) / mech_denom[safe]
        chi_aa[safe] = 1.0 / denom
    if np.any(~safe) and g_eff == 0.0:
        chi_aa[~safe] = 1.0 / (0.5 * k - 1j * (omega[~safe] - detuning_eff))
    s21 = -np.sqrt(k1 * k2) * chi_aa
    s11 = 1.0 - k1 * chi_aa
    trans = np.asarray(np.abs(s21) ** 2, dtype=np.float64)
    refl = np.asarray(np.abs(s11) ** 2, dtype=np.float64)
    return TransmissionSpectrum(
        omega=omega,
        s11=np.asarray(s11, dtype=np.complex128),
        s21=np.asarray(s21, dtype=np.complex128),
        transmission=trans,
        reflection=refl,
    )


@jaxtyped(typechecker=beartype)
def optomechanics_transmission_spectrum(
    omega: Float[np.ndarray, " n"],
    config: OptomechanicsConfig,
    detuning_eff: float,
    g_eff: float,
    *,
    bath: BathConfig | None = None,
    allow_unstable: bool = False,
) -> TransmissionSpectrum:
    """Compute linearized two-sided optomechanical transmission from the full 4x4 ``A_eff``.

    Checks exact eigenvalue stability before computing the steady-state
    spectrum. In blue-detuned or parametrically unstable regimes, raises
    ``ValueError`` containing ``max_growth_rate`` unless ``allow_unstable=True``.

    When ``bath`` is provided with ``bath.alpha > 0``, replaces the Markovian
    mechanical susceptibility with the non-Markovian self-energy ``Sigma_B(omega)``
    entering the mechanical ``p``-equation of motion.
    """
    stab = check_optomechanics_stability(config, detuning_eff, g_eff)
    if not stab.is_stable and not allow_unstable:
        raise ValueError(
            "Optomechanical steady state is dynamically unstable "
            f"(max_growth_rate = {stab.max_growth_rate:.4e} > 0, "
            f"routh_hurwitz_ok = {stab.routh_hurwitz_ok}). "
            "Pass allow_unstable=True to inspect the raw response."
        )

    a_eff = linearized_drift_matrix(config, detuning_eff, g_eff)
    k1, k2 = config.kappa_1, config.kappa_2
    n_w = omega.shape[0]
    chi_aa = np.zeros(n_w, dtype=np.complex128)
    eye4 = np.eye(4, dtype=np.complex128)
    # Complex mode basis vector a = (x + i p) / sqrt(2).
    u_a = np.array([1.0, 1j, 0.0, 0.0], dtype=np.complex128) / np.sqrt(2.0)
    v_ad = np.array([1.0, -1j, 0.0, 0.0], dtype=np.complex128) / np.sqrt(2.0)

    sigma_b = bath_self_energy(omega, bath) if (bath is not None and bath.alpha > 0.0) else None
    for i, w in enumerate(omega):
        a_w = a_eff.astype(np.complex128).copy()
        if sigma_b is not None:
            # Structured bath replaces constant mechanical damping with self-energy
            # delta(omega_m^2) = 2 Re Sigma_B, gamma_eff = -2 Im Sigma_B = 2 pi J(omega).
            a_w[3, 2] -= 2.0 * sigma_b[i].real
            a_w[3, 3] = 2.0 * sigma_b[i].imag  # -gamma_eff(omega)
        chi_r = np.linalg.solve(-1j * w * eye4 - a_w, eye4)
        # chi_aa(w) = u_a^T chi_R(w) v_ad (matches <a, a^dag> response).
        chi_aa[i] = u_a @ chi_r @ v_ad

    s21 = -np.sqrt(k1 * k2) * chi_aa
    s11 = 1.0 - k1 * chi_aa
    return TransmissionSpectrum(
        omega=omega,
        s11=np.asarray(s11, dtype=np.complex128),
        s21=np.asarray(s21, dtype=np.complex128),
        transmission=np.asarray(np.abs(s21) ** 2, dtype=np.float64),
        reflection=np.asarray(np.abs(s11) ** 2, dtype=np.float64),
        stability=stab,
    )


def _kerr_liouvillian(config: KerrCavityConfig) -> tuple[np.ndarray, np.ndarray]:
    """Build exact Liouvillian superoperator ``L`` in column-stacked vectorization."""
    d = config.fock_dim
    a = annihilation_op(d).astype(np.complex128)
    adag = a.T.conj()
    n_op = adag @ a
    h = (
        config.detuning_0 * n_op
        + 0.5 * config.chi * (adag @ adag @ a @ a)
        + 1j * config.drive_amplitude * (adag - a)
    )
    eye = np.eye(d, dtype=np.complex128)
    k = config.kappa_total
    # vec(A X B) = (B^T kron A) vec(X) in Fortran ('F') order.
    liou = -1j * (np.kron(eye, h) - np.kron(h.T, eye))
    liou += k * (
        np.kron(a.conj(), a) - 0.5 * np.kron(eye, adag @ a) - 0.5 * np.kron((adag @ a).T, eye)
    )
    return liou, a


@beartype
def solve_kerr_steady_state(config: KerrCavityConfig) -> KerrSteadyStateResult:
    """Solve exact Lindblad steady state ``L rho_ss = 0`` for a driven Kerr cavity."""
    d = config.fock_dim
    liou, a = _kerr_liouvillian(config)
    adag = a.T.conj()

    # Replace the first row with the trace normalization constraint Tr(rho) = 1.
    mat = liou.copy()
    rhs = np.zeros(d * d, dtype=np.complex128)
    trace_row = np.eye(d, dtype=np.complex128).ravel(order="F")
    mat[0, :] = trace_row
    rhs[0] = 1.0
    vec_rho = np.linalg.solve(mat, rhs)
    rho = vec_rho.reshape((d, d), order="F")
    rho = np.asarray(0.5 * (rho + rho.conj().T), dtype=np.complex128)
    rho = rho / float(assert_real_residual(np.trace(rho), name="kerr_rho_trace"))

    alpha_ss = complex(np.trace(rho @ a))
    n_mean = float(assert_real_residual(np.trace(rho @ (adag @ a)), name="kerr_n_mean"))
    n2_norm = float(
        assert_real_residual(np.trace(rho @ (adag @ adag @ a @ a)), name="kerr_n2_norm")
    )
    g2_0 = n2_norm / (n_mean**2) if n_mean > 1e-14 else 0.0
    return KerrSteadyStateResult(
        rho_ss=np.asarray(rho, dtype=np.complex128),
        alpha_ss=alpha_ss,
        mean_photon_number=n_mean,
        g2_zero=g2_0,
    )


@jaxtyped(typechecker=beartype)
def kerr_cavity_transmission_spectrum(
    omega: Float[np.ndarray, " n"],
    config: KerrCavityConfig,
    *,
    steady_state: KerrSteadyStateResult | None = None,
) -> TransmissionSpectrum:
    """Compute exact driven Kerr-cavity QED probe transmission via quantum regression.

    Uses the Kubo response formula:

    .. math::

        \\chi_{aa}(\\omega) = -\\operatorname{Tr}\\!\\left[
            \\hat{a}\\,(i\\omega\\mathbf{I} + \\mathcal{L})^{-1}
            ([\\hat{a}^\\dagger, \\hat{\\rho}_{\\text{ss}}])
        \\right], \\qquad
        S_{21}(\\omega) = -\\sqrt{\\kappa_1\\kappa_2}\\,\\chi_{aa}(\\omega).
    """
    ss = steady_state if steady_state is not None else solve_kerr_steady_state(config)
    d = config.fock_dim
    liou, a = _kerr_liouvillian(config)
    adag = a.T.conj()
    comm = (adag @ ss.rho_ss - ss.rho_ss @ adag).ravel(order="F")
    eye = np.eye(d * d, dtype=np.complex128)
    a_bra = a.T.ravel(order="F")  # Tr(a @ X) = sum a^T * X

    k1, k2 = config.kappa_1, config.kappa_2
    chi_aa = np.zeros(omega.shape[0], dtype=np.complex128)
    trace_row = np.eye(d, dtype=np.complex128).ravel(order="F")
    for i, w in enumerate(omega):
        mat = 1j * w * eye + liou
        rhs = comm
        if abs(w) < 1e-10:
            # L is singular at w = 0; restrict to exact traceless subspace Tr(X) = 0.
            mat = mat.copy()
            rhs = comm.copy()
            mat[0, :] = trace_row
            rhs[0] = 0.0
        vec_x = np.linalg.solve(mat, rhs)
        chi_aa[i] = -np.dot(a_bra, vec_x)

    s21 = -np.sqrt(k1 * k2) * chi_aa
    s11 = 1.0 - k1 * chi_aa
    return TransmissionSpectrum(
        omega=omega,
        s11=np.asarray(s11, dtype=np.complex128),
        s21=np.asarray(s21, dtype=np.complex128),
        transmission=np.asarray(np.abs(s21) ** 2, dtype=np.float64),
        reflection=np.asarray(np.abs(s11) ** 2, dtype=np.float64),
    )
