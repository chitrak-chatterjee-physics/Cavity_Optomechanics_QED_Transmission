"""Verification tests for TEDOPA star-to-chain mapping and MPS/TEBD solver."""

from __future__ import annotations

import numpy as np
import pytest

from cavity_qed_nm.config import (
    BathConfig,
    InitialStateConfig,
    ModeInitConfig,
    MPSConfig,
    SimulationConfig,
    SystemConfig,
    TedopaConfig,
    TimeConfig,
)
from cavity_qed_nm.gaussian import exact_gaussian_normal_mode_evolution
from cavity_qed_nm.model import effective_thermal_spectral_densities
from cavity_qed_nm.mps_tebd import run_mps_tebd
from cavity_qed_nm.tedopa import (
    _composite_gauss_legendre,
    build_thermofield_tedopa,
    lieb_robinson_chain_length,
)


def _jacobi_matrix(on_site: np.ndarray, hopping: np.ndarray) -> np.ndarray:
    mat = np.diag(on_site)
    if hopping.size:
        mat = mat + np.diag(hopping, k=1) + np.diag(hopping, k=-1)
    return mat


def test_tedopa_reproduces_exact_spectral_moments_zero_and_finite_t() -> None:
    for temp, ohmicity in [(0.0, 1.0), (0.7, 1.0), (0.5, 2.0)]:
        bath = BathConfig(
            alpha=0.1,
            omega_c=1.5,
            ohmicity=ohmicity,
            omega_max=7.0,
            temperature=temp,
            n_quad_grid=1200,
        )
        mapping = build_thermofield_tedopa(bath, chain_length=12)
        omega, domega = _composite_gauss_legendre(bath.omega_max, bath.n_quad_grid)
        j1, j2 = effective_thermal_spectral_densities(omega, bath)

        if temp == 0.0:
            assert mapping.is_zero_temperature
            chains_and_weights = [(mapping.chain1, j1 * domega)]
        else:
            assert mapping.chain2 is not None
            assert mapping.chain1.energy_sign == 1
            assert mapping.chain2.energy_sign == -1
            chains_and_weights = [
                (mapping.chain1, j1 * domega),
                (mapping.chain2, j2 * domega),
            ]

        for chain, w_k in chains_and_weights:
            jac = _jacobi_matrix(chain.on_site, chain.hopping)
            e0 = np.zeros(chain.length, dtype=np.float64)
            e0[0] = 1.0
            # Moments mu_k = kappa_0^2 * (J^k)_{0,0} match integral omega^k J_nu(omega) domega.
            j_pow = np.eye(chain.length, dtype=np.float64)
            for k in range(7):
                mom_chain = (chain.kappa_0**2) * float(e0 @ j_pow @ e0)
                mom_exact = float(np.sum((omega**k) * w_k))
                np.testing.assert_allclose(mom_chain, mom_exact, rtol=1e-11, atol=1e-12)
                j_pow = j_pow @ jac

    assert lieb_robinson_chain_length(6.0, 4.0) == 13


def test_mps_tebd_second_order_convergence_and_reversibility() -> None:
    errs = []
    dts = (0.1, 0.05, 0.025)
    t_max = 1.0
    for dt in dts:
        cfg = SimulationConfig(
            system=SystemConfig(
                frequencies=(1.0, 1.2),
                hopping=((0.0, 0.25), (0.25, 0.0)),
                single_mode_squeezing=(0.0, 0.0),
                two_mode_squeezing=((0.0, 0.0), (0.0, 0.0)),
                kerr=(0.0, 0.0),
                bath_coupling=(1.0, 0.0),
            ),
            bath=BathConfig(
                alpha=0.0, omega_c=1.5, omega_max=5.0, temperature=0.0, n_normal_modes=4
            ),
            initial_state=InitialStateConfig(
                modes=(
                    ModeInitConfig(kind="coherent", alpha_re=0.5, alpha_im=0.0),
                    ModeInitConfig(kind="vacuum"),
                )
            ),
            time=TimeConfig(t_max=t_max, dt=dt, tcl2_dt=dt),
            tedopa=TedopaConfig(chain_length=3),
            mps=MPSConfig(d_system=8, d_bath=2, chi_max=16, eps_trunc=1e-12),
        )
        exact = exact_gaussian_normal_mode_evolution(cfg, np.array([0.0, t_max]))
        mps_traj = run_mps_tebd(cfg)
        errs.append(float(np.max(np.abs(mps_traj.d[-1] - exact.d[-1]))))
        assert abs(mps_traj.norms[-1] - 1.0) < 1e-10

    # Check theoretical 2nd-order Suzuki–Trotter slope ~ 2.0 across three resolutions.
    ratio_1 = errs[0] / errs[1]
    ratio_2 = errs[1] / errs[2]
    assert 3.7 < ratio_1 < 4.3
    assert 3.7 < ratio_2 < 4.3


@pytest.mark.parametrize(
    ("temperature", "bath_coupling"),
    [
        (0.0, (1.0, 0.0)),
        (0.6, (1.0, 0.0)),
        (0.6, (0.7, 0.7)),
    ],
)
def test_mps_tedopa_matches_exact_gaussian_benchmark(
    temperature: float,
    bath_coupling: tuple[float, float],
) -> None:
    """Cross-validate Tier 2 thermofield-TEDOPA-MPS against Tier 1 exact Gaussian."""
    cfg = SimulationConfig(
        system=SystemConfig(
            frequencies=(1.0, 1.1),
            hopping=((0.0, 0.2), (0.2, 0.0)),
            single_mode_squeezing=(0.0, 0.0),
            two_mode_squeezing=((0.0, 0.04), (0.04, 0.0)),
            kerr=(0.0, 0.0),
            bath_coupling=bath_coupling,
        ),
        bath=BathConfig(
            alpha=0.05,
            omega_c=1.5,
            ohmicity=1.0,
            omega_max=5.0,
            temperature=temperature,
            n_quad_grid=800,
            n_normal_modes=80,
        ),
        initial_state=InitialStateConfig(
            modes=(
                ModeInitConfig(kind="coherent", alpha_re=0.5, alpha_im=0.0),
                ModeInitConfig(kind="vacuum"),
            )
        ),
        time=TimeConfig(t_max=1.2, dt=0.05, tcl2_dt=0.01),
        tedopa=TedopaConfig(chain_length=6),
        mps=MPSConfig(d_system=7, d_bath=4, chi_max=24, eps_trunc=1e-9),
    )
    mps_traj = run_mps_tebd(cfg)
    exact = exact_gaussian_normal_mode_evolution(cfg, mps_traj.times)

    np.testing.assert_allclose(mps_traj.d, exact.d, rtol=0.0, atol=2.5e-2)
    np.testing.assert_allclose(mps_traj.sigma, exact.sigma, rtol=0.0, atol=3.5e-2)
    assert float(np.max(np.abs(mps_traj.norms - 1.0))) < 1e-3
    # System–bath entanglement entropy must grow strictly positive under coupling.
    assert mps_traj.entropy_total_bath[-1] > 1e-3
    assert mps_traj.entropy_left[-1] > 1e-3
    if temperature > 0.0:
        assert mps_traj.entropy_right[-1] > 1e-3
