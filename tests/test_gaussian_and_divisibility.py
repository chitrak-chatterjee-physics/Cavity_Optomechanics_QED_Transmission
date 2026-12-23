"""Physics invariant, analytic-limit, and oracle tests for Tier 1 Gaussian & divisibility."""

from __future__ import annotations

import numpy as np
import pytest

from cavity_qed_nm.config import (
    BathConfig,
    InitialStateConfig,
    ModeInitConfig,
    SimulationConfig,
    SystemConfig,
    TimeConfig,
)
from cavity_qed_nm.constants import symplectic_form
from cavity_qed_nm.divisibility import (
    divisibility_from_generators,
    divisibility_from_maps,
    gaussian_logarithmic_negativity,
    min_uncertainty_eigenvalue,
    symplectic_eigenvalues,
)
from cavity_qed_nm.gaussian import (
    exact_gaussian_normal_mode_evolution,
    gaussian_wigner,
    initial_gaussian_moments,
    solve_tcl2,
    tcl2_memory_kernels,
)
from cavity_qed_nm.model import system_quadratic_matrix


def test_symplectic_form_algebra() -> None:
    for n_modes in (1, 2, 3):
        omega = symplectic_form(n_modes)
        assert omega.shape == (2 * n_modes, 2 * n_modes)
        np.testing.assert_allclose(omega.T, -omega, atol=1e-15)
        np.testing.assert_allclose(omega @ omega, -np.eye(2 * n_modes), atol=1e-15)


def test_initial_gaussian_states_satisfy_uncertainty_and_tmsv_entanglement() -> None:
    init_prod = InitialStateConfig(
        modes=(
            ModeInitConfig(kind="coherent", alpha_re=1.2, alpha_im=-0.5),
            ModeInitConfig(kind="squeezed_vacuum", r=0.7, phi=0.4),
        )
    )
    d0, sig0 = initial_gaussian_moments(init_prod)
    np.testing.assert_allclose(d0[:2], [np.sqrt(2.0) * 1.2, -np.sqrt(2.0) * 0.5], atol=1e-14)
    assert min_uncertainty_eigenvalue(sig0) >= -1e-14
    np.testing.assert_allclose(symplectic_eigenvalues(sig0), [0.5, 0.5], atol=1e-13)

    r_tms = 0.65
    init_tmsv = InitialStateConfig(
        modes=(ModeInitConfig(), ModeInitConfig()),
        two_mode_squeeze_r=r_tms,
        two_mode_squeeze_phi=0.3,
    )
    d_t, sig_t = initial_gaussian_moments(init_tmsv)
    np.testing.assert_allclose(d_t, 0.0, atol=1e-15)
    assert min_uncertainty_eigenvalue(sig_t) >= -1e-14
    expected_en = 2.0 * r_tms / np.log(2.0)
    np.testing.assert_allclose(
        gaussian_logarithmic_negativity(sig_t), expected_en, rtol=1e-12, atol=1e-12
    )


def test_closed_two_mode_gaussian_matches_analytic_beam_splitter() -> None:
    omega0 = 1.0
    j_hop = 0.35
    cfg = SimulationConfig(
        system=SystemConfig(
            frequencies=(omega0, omega0),
            hopping=((0.0, j_hop), (j_hop, 0.0)),
            single_mode_squeezing=(0.0, 0.0),
            two_mode_squeezing=((0.0, 0.0), (0.0, 0.0)),
            kerr=(0.0, 0.0),
            bath_coupling=(1.0, 0.0),
        ),
        bath=BathConfig(alpha=0.0, omega_c=2.0, omega_max=6.0, temperature=0.0, n_normal_modes=4),
        initial_state=InitialStateConfig(
            modes=(
                ModeInitConfig(kind="coherent", alpha_re=1.0, alpha_im=0.0),
                ModeInitConfig(kind="vacuum"),
            )
        ),
        time=TimeConfig(t_max=4.0, dt=0.2, tcl2_dt=0.02),
    )
    times = np.linspace(0.0, 4.0, 21)
    traj = exact_gaussian_normal_mode_evolution(cfg, times)

    # Analytic energies: <x_j^2 + p_j^2>/2 = 0.5 + |alpha_j(t)|^2 with
    # alpha_0(t) = cos(J t) e^{-i w t}, alpha_1(t) = -i sin(J t) e^{-i w t}.
    alpha0 = np.cos(j_hop * times) * np.exp(-1j * omega0 * times)
    alpha1 = -1j * np.sin(j_hop * times) * np.exp(-1j * omega0 * times)
    np.testing.assert_allclose(traj.d[:, 0], np.sqrt(2.0) * alpha0.real, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(traj.d[:, 1], np.sqrt(2.0) * alpha0.imag, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(traj.d[:, 2], np.sqrt(2.0) * alpha1.real, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(traj.d[:, 3], np.sqrt(2.0) * alpha1.imag, rtol=1e-12, atol=1e-12)

    # Symplectic invariance: X(t)^T Omega X(t) = Omega for closed system.
    omega = symplectic_form(2)
    for i in range(times.shape[0]):
        np.testing.assert_allclose(
            traj.x_map[i].T @ omega @ traj.x_map[i], omega, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(traj.sigma[i], 0.5 * np.eye(4), rtol=1e-12, atol=1e-12)


def test_open_gaussian_preserves_uncertainty_and_tcl2_converges_at_weak_coupling() -> None:
    times = np.linspace(0.0, 4.0, 81)
    errors = []
    for alpha in (0.04, 0.01):
        cfg = SimulationConfig(
            system=SystemConfig(
                frequencies=(1.0, 1.15),
                hopping=((0.0, 0.15), (0.15, 0.0)),
                single_mode_squeezing=(0.0, 0.0),
                two_mode_squeezing=((0.0, 0.04), (0.04, 0.0)),
                kerr=(0.0, 0.0),
                bath_coupling=(1.0, 0.0),
            ),
            bath=BathConfig(
                alpha=alpha,
                omega_c=2.0,
                ohmicity=1.0,
                omega_max=8.0,
                temperature=0.5,
                n_quad_grid=800,
                n_normal_modes=100,
            ),
            initial_state=InitialStateConfig(
                modes=(
                    ModeInitConfig(kind="coherent", alpha_re=0.7, alpha_im=0.0),
                    ModeInitConfig(kind="squeezed_vacuum", r=0.3, phi=0.0),
                )
            ),
            time=TimeConfig(t_max=4.0, dt=0.05, tcl2_dt=0.01),
        )
        exact = exact_gaussian_normal_mode_evolution(cfg, times)
        tcl2 = solve_tcl2(cfg, times)

        for sig in exact.sigma:
            assert min_uncertainty_eigenvalue(sig) >= -1e-11
        # TCL2 is O(alpha) accurate; discrepancy against exact is O(alpha^2).
        rel_err = np.max(np.abs(exact.sigma - tcl2.sigma))
        errors.append(rel_err)

    # Halving x2 -> quartering alpha should reduce O(alpha^2) error by > 8x.
    assert errors[1] < errors[0] / 8.0
    assert errors[1] < 5e-3


def test_divisibility_lindblad_and_non_markovian_witnesses() -> None:
    # Pure Markovian Lindblad: A = Omega H_S - (gamma/2) I, D = gamma (n_th + 0.5) I.
    gamma = 0.2
    n_th = 0.3
    sys_cfg = SystemConfig(frequencies=(1.0, 1.2), hopping=((0.0, 0.1), (0.1, 0.0)))
    a_s = symplectic_form(2) @ system_quadratic_matrix(sys_cfg)
    times = np.linspace(0.0, 2.0, 21)
    drift = np.broadcast_to(a_s - 0.5 * gamma * np.eye(4), (21, 4, 4)).copy()
    diff = np.broadcast_to(gamma * (n_th + 0.5) * np.eye(4), (21, 4, 4)).copy()
    diag = divisibility_from_generators(times, drift, diff)

    np.testing.assert_allclose(diag.wigner_min_eig, gamma * (n_th + 0.5), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(diag.cp_min_eig, gamma * n_th, rtol=1e-12, atol=1e-12)
    assert diag.wigner_measure == 0.0
    assert diag.cp_measure == 0.0

    # Non-Markovian structured Ohmic bath must violate Wigner stochastic divisibility.
    cfg = SimulationConfig(
        system=SystemConfig(frequencies=(1.0, 1.0), hopping=((0.0, 0.2), (0.2, 0.0))),
        bath=BathConfig(
            alpha=0.1, omega_c=1.0, ohmicity=1.0, omega_max=5.0, temperature=0.0, n_normal_modes=80
        ),
        initial_state=InitialStateConfig(modes=(ModeInitConfig(), ModeInitConfig())),
        time=TimeConfig(t_max=3.0, dt=0.05, tcl2_dt=0.01),
    )
    t_grid = np.linspace(0.0, 3.0, 61)
    exact = exact_gaussian_normal_mode_evolution(cfg, t_grid)
    d_exact = divisibility_from_maps(exact.times, exact.x_map, exact.y_map)
    assert np.min(d_exact.wigner_min_eig) < -1e-3
    assert d_exact.wigner_measure > 0.0

    # Check TCL2 memory kernels obey eta(0) = 0 and nu(0) > 0.
    nu, eta = tcl2_memory_kernels(np.array([0.0, 0.5]), cfg.bath)
    assert eta[0] == pytest.approx(0.0, abs=1e-15)
    assert nu[0] > 0.0


def test_gaussian_wigner_normalization_and_validation() -> None:
    d = np.array([0.3, -0.4])
    sigma = np.array([[0.7, 0.1], [0.1, 0.6]])
    x = np.linspace(-5.0, 5.0, 81)
    p = np.linspace(-5.0, 5.0, 81)
    xx, pp = np.meshgrid(x, p, indexing="ij")
    pts = np.stack([xx.ravel(), pp.ravel()], axis=-1)
    w = gaussian_wigner(pts, d, sigma).reshape(xx.shape)
    integral = float(np.trapezoid(np.trapezoid(w, p, axis=1), x, axis=0))
    np.testing.assert_allclose(integral, 1.0, rtol=1e-5, atol=1e-5)

    with pytest.raises(ValueError, match="positive"):
        SystemConfig(frequencies=(-1.0, 1.0))
    with pytest.raises(ValueError, match="symmetric"):
        SystemConfig(hopping=((0.0, 0.2), (0.1, 0.0)))
