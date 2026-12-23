"""Physics invariants and benchmark tests for cavity optomechanics & QED transmission."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from cavity_qed_nm.config import (
    BathConfig,
    InitialStateConfig,
    ModeInitConfig,
    MPSConfig,
    TedopaConfig,
    TimeConfig,
)
from cavity_qed_nm.model import annihilation_op, spectral_density, system_quadratic_matrix
from cavity_qed_nm.optomechanics import (
    KerrCavityConfig,
    OptomechanicsConfig,
    check_optomechanics_stability,
    find_kerr_steady_state_photon_numbers,
    find_optomechanics_steady_states,
    linearized_system_config,
    radiation_pressure_pair_hamiltonian,
    run_optomechanics_mps,
)
from cavity_qed_nm.transmission import (
    bath_self_energy,
    kerr_cavity_transmission_spectrum,
    omit_analytic_transmission,
    optomechanics_transmission_spectrum,
    solve_kerr_steady_state,
)


def test_optomechanics_steady_states_and_bistability() -> None:
    # Single-root red-detuned OMIT regime.
    cfg = OptomechanicsConfig(
        detuning_0=1.0, omega_m=1.0, g0=0.01, drive_amplitude=1.0, kappa_1=0.1, kappa_2=0.1
    )
    states = find_optomechanics_steady_states(cfg)
    assert len(states) == 1
    ss = states[0]
    assert ss.stability.is_stable and ss.stability.routh_hurwitz_ok
    assert ss.stability.max_growth_rate < 0.0
    # Verify exact complex fixed-point residual: (k/2 + i Delta) alpha = E.
    resid = (0.5 * cfg.kappa_total + 1j * ss.detuning_eff) * ss.alpha_complex - cfg.drive_amplitude
    assert abs(resid) < 1e-12

    # Bistable regime (3 real positive roots): Delta_0 > 0 inside the hysteresis loop.
    cfg_bi = OptomechanicsConfig(
        detuning_0=0.6, omega_m=1.0, g0=0.15, drive_amplitude=0.3, kappa_1=0.05, kappa_2=0.05
    )
    bi_states = find_optomechanics_steady_states(cfg_bi)
    assert len(bi_states) == 3
    for st in bi_states:
        r = (
            0.5 * cfg_bi.kappa_total + 1j * st.detuning_eff
        ) * st.alpha_complex - cfg_bi.drive_amplitude
        assert abs(r) < 1e-11


def test_linearized_system_config_matches_fock_hamiltonian() -> None:
    cfg = OptomechanicsConfig(detuning_0=1.0, omega_m=1.2, g0=0.05, drive_amplitude=0.8)
    ss = find_optomechanics_steady_states(cfg)[0]
    sys_cfg = linearized_system_config(ss, cfg.omega_m)
    h_r = system_quadratic_matrix(sys_cfg)

    # Compare 1/2 R^T H_R R against direct Fock matrix Delta a^dag a + w_m b^dag b - G(a+a^dag)(b+b^dag).
    # Pad Fock basis by +1 so x^2 + p^2 = 2 a^dag a + 1 has no boundary artifact on n < d.
    d = 3
    dp = d + 1
    a = annihilation_op(dp)
    eye = np.eye(dp)
    a1 = np.kron(a, eye)
    a2 = np.kron(eye, a)
    x1 = (a1 + a1.T) / np.sqrt(2.0)
    p1 = -1j * (a1 - a1.T) / np.sqrt(2.0)
    x2 = (a2 + a2.T) / np.sqrt(2.0)
    p2 = -1j * (a2 - a2.T) / np.sqrt(2.0)
    r_ops = [x1, p1, x2, p2]
    h_from_quad = np.zeros((dp * dp, dp * dp), dtype=np.complex128)
    for j in range(4):
        for k in range(4):
            h_from_quad += 0.5 * h_r[j, k] * (r_ops[j] @ r_ops[k])
    h_fock = (
        ss.detuning_eff * (a1.T @ a1)
        + cfg.omega_m * (a2.T @ a2)
        - ss.g_eff * ((a1 + a1.T) @ (a2 + a2.T))
    )
    shift = 0.5 * (ss.detuning_eff + cfg.omega_m) * np.eye(dp * dp)
    idx = [i * dp + j for i in range(d) for j in range(d)]
    np.testing.assert_allclose(
        h_from_quad[np.ix_(idx, idx)], (h_fock + shift)[np.ix_(idx, idx)], rtol=1e-12, atol=1e-12
    )


def test_blue_detuned_instability_reports_flag_and_blocks_silent_spectrum() -> None:
    cfg = OptomechanicsConfig(
        detuning_0=-1.0,
        omega_m=1.0,
        g0=0.05,
        drive_amplitude=1.0,
        kappa_1=0.1,
        kappa_2=0.1,
        gamma_m=0.002,
    )
    stab = check_optomechanics_stability(cfg, detuning_eff=-1.0, g_eff=0.15)
    assert not stab.is_stable
    assert not stab.routh_hurwitz_ok
    assert stab.max_growth_rate > 0.0

    omega = np.linspace(-2.0, 2.0, 21)
    with pytest.raises(ValueError, match="unstable.*max_growth_rate"):
        optomechanics_transmission_spectrum(omega, cfg, detuning_eff=-1.0, g_eff=0.15)

    # Explicit opt-in still returns the stability report attached.
    spec = optomechanics_transmission_spectrum(
        omega, cfg, detuning_eff=-1.0, g_eff=0.15, allow_unstable=True
    )
    assert spec.stability is not None and not spec.stability.is_stable


def test_bare_cavity_unitarity_and_omit_benchmark() -> None:
    omega = np.linspace(0.5, 1.5, 201)
    cfg = OptomechanicsConfig(
        detuning_0=1.0,
        omega_m=1.0,
        g0=0.0,
        drive_amplitude=0.0,
        kappa_1=0.1,
        kappa_2=0.1,
        kappa_int=0.0,
        gamma_m=0.005,
    )
    spec = optomechanics_transmission_spectrum(omega, cfg, detuning_eff=1.0, g_eff=0.0)
    # Exact unitarity when kappa_int == 0 and G == 0.
    np.testing.assert_allclose(spec.transmission + spec.reflection, 1.0, rtol=1e-12, atol=1e-12)
    idx_res = int(np.argmin(np.abs(omega - 1.0)))
    np.testing.assert_allclose(spec.transmission[idx_res], 1.0, atol=1e-12)
    np.testing.assert_allclose(spec.reflection[idx_res], 0.0, atol=1e-12)

    # Red-detuned resolved-sideband OMIT: sharp transmission dip at omega = omega_m.
    cfg_omit = OptomechanicsConfig(
        detuning_0=1.0,
        omega_m=1.0,
        g0=0.01,
        drive_amplitude=1.0,
        kappa_1=0.1,
        kappa_2=0.1,
        gamma_m=0.005,
    )
    ss = find_optomechanics_steady_states(cfg_omit)[0]
    w_omit = np.linspace(0.85, 1.15, 301)
    spec_full = optomechanics_transmission_spectrum(w_omit, cfg_omit, ss.detuning_eff, ss.g_eff)
    spec_rwa = omit_analytic_transmission(w_omit, cfg_omit, ss.detuning_eff, ss.g_eff)
    np.testing.assert_allclose(spec_full.transmission, spec_rwa.transmission, rtol=0.0, atol=2e-2)

    # In the RWA benchmark with gamma_m=0, ordinary unitarity holds identically.
    cfg_lossless = OptomechanicsConfig(
        detuning_0=1.0, omega_m=1.0, g0=0.01, kappa_1=0.1, kappa_2=0.1, gamma_m=0.0
    )
    spec_ll = omit_analytic_transmission(w_omit, cfg_lossless, 1.0, 0.05)
    np.testing.assert_allclose(
        spec_ll.transmission + spec_ll.reflection, 1.0, rtol=1e-12, atol=1e-12
    )


def test_bath_self_energy_matches_spectral_density_and_modifies_spectrum() -> None:
    bath = BathConfig(alpha=0.02, omega_c=2.0, ohmicity=1.0, omega_max=6.0, n_quad_grid=1200)
    omega = np.linspace(0.2, 2.0, 51)
    sigma_b = bath_self_energy(omega, bath)
    np.testing.assert_allclose(sigma_b.imag, -np.pi * spectral_density(omega, bath), rtol=1e-12)
    assert np.all(np.isfinite(sigma_b.real))

    cfg = OptomechanicsConfig(
        detuning_0=1.0, omega_m=1.0, g0=0.01, kappa_1=0.1, kappa_2=0.1, gamma_m=0.005
    )
    spec_nm = optomechanics_transmission_spectrum(omega, cfg, 1.0, 0.08, bath=bath)
    assert np.all(np.isfinite(spec_nm.transmission))
    assert np.max(spec_nm.transmission) > 0.5


def test_single_photon_radiation_pressure_mps_matches_exact_fock_oracle() -> None:
    d_s = 6
    g0 = 0.25
    omega_m = 1.0
    detuning_0 = 0.8
    drive = 0.1
    t_max = 0.6

    bath = BathConfig(alpha=0.0, omega_c=1.5, omega_max=4.0, temperature=0.0, n_normal_modes=4)
    init = InitialStateConfig(
        modes=(ModeInitConfig(kind="coherent", alpha_re=0.5, alpha_im=0.0), ModeInitConfig())
    )
    mps_traj = run_optomechanics_mps(
        detuning_0=detuning_0,
        omega_m=omega_m,
        g0=g0,
        drive_amplitude=drive,
        bath=bath,
        initial_state=init,
        time_cfg=TimeConfig(t_max=t_max, dt=0.025, tcl2_dt=0.025),
        tedopa_cfg=TedopaConfig(chain_length=2),
        mps_cfg=MPSConfig(d_system=d_s, d_bath=2, chi_max=16, eps_trunc=1e-12),
    )

    # Exact closed-system Fock oracle.
    a = annihilation_op(d_s)
    eye = np.eye(d_s)
    a1 = np.kron(a, eye)
    a2 = np.kron(eye, a)
    h_tot = (
        detuning_0 * (a1.T @ a1)
        + 1j * drive * (a1.T - a1)
        + omega_m * (a2.T @ a2)
        + radiation_pressure_pair_hamiltonian(g0, d_s, d_s)
    )
    psi0 = np.kron(expm(0.5 * a.T - 0.5 * a)[:, 0], eye[:, 0])
    psi0 = psi0 / np.linalg.norm(psi0)
    psi_t = expm(-1j * h_tot * t_max) @ psi0
    rho_exact = np.outer(psi_t, psi_t.conj())
    np.testing.assert_allclose(mps_traj.rho_system[-1], rho_exact, rtol=0.0, atol=2e-3)


def test_driven_kerr_cavity_lorentzian_limit_and_photon_blockade() -> None:
    # Linear limit (chi = 0): exact match to bare cavity Lorentzian.
    cfg_lin = KerrCavityConfig(
        detuning_0=0.2, chi=0.0, drive_amplitude=0.05, kappa_1=0.1, kappa_2=0.1, fock_dim=10
    )
    omega = np.linspace(-0.8, 0.8, 65)
    spec_lin = kerr_cavity_transmission_spectrum(omega, cfg_lin)
    expected_s21 = -np.sqrt(0.1 * 0.1) / (0.1 - 1j * (omega - 0.2))
    np.testing.assert_allclose(spec_lin.s21, expected_s21, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(spec_lin.transmission + spec_lin.reflection, 1.0, atol=1e-10)

    # Semiclassical Kerr cubic roots satisfy exact steady-state equation.
    cfg_bi = KerrCavityConfig(
        detuning_0=-0.6, chi=0.2, drive_amplitude=0.35, kappa_1=0.05, kappa_2=0.05, fock_dim=10
    )
    roots = find_kerr_steady_state_photon_numbers(cfg_bi)
    assert len(roots) == 3
    for n_s in roots:
        lhs = (0.25 * cfg_bi.kappa_total**2 + (cfg_bi.detuning_0 + cfg_bi.chi * n_s) ** 2) * n_s
        np.testing.assert_allclose(lhs, cfg_bi.drive_amplitude**2, rtol=1e-11, atol=1e-11)

    # Strong Kerr photon blockade (chi >> kappa, resonant drive): g^(2)(0) << 1
    # and coherent two-level saturation suppresses resonant probe transmission below 1.
    cfg_block = KerrCavityConfig(
        detuning_0=0.0, chi=1.2, drive_amplitude=0.04, kappa_1=0.1, kappa_2=0.1, fock_dim=10
    )
    ss = solve_kerr_steady_state(cfg_block)
    assert 0.0 < ss.g2_zero < 0.05
    spec_kerr = kerr_cavity_transmission_spectrum(
        np.linspace(-0.5, 1.8, 47), cfg_block, steady_state=ss
    )
    assert np.all(np.isfinite(spec_kerr.transmission))
    assert 0.25 < np.max(spec_kerr.transmission) < 0.5

    # In the ultra-weak drive limit under blockade, transmission approaches 1 at omega=0.
    cfg_weak = KerrCavityConfig(
        detuning_0=0.0, chi=1.2, drive_amplitude=0.005, kappa_1=0.1, kappa_2=0.1, fock_dim=10
    )
    spec_weak = kerr_cavity_transmission_spectrum(np.array([0.0]), cfg_weak)
    assert spec_weak.transmission[0] > 0.95
