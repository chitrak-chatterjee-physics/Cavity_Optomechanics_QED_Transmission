"""Tests for displaced-parity Wigner function, negativity volume, and Kerr non-Gaussianity."""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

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
from cavity_qed_nm.divisibility import gaussian_logarithmic_negativity
from cavity_qed_nm.gaussian import initial_gaussian_moments, single_mode_gaussian_wigner_grid
from cavity_qed_nm.model import annihilation_op
from cavity_qed_nm.mps_tebd import (
    _single_mode_initial_ket,
    _two_mode_squeezed_vacuum_ket,
    run_mps_tebd,
)
from cavity_qed_nm.observables import (
    fock_logarithmic_negativity,
    purity,
    wigner_from_density_matrix,
    wigner_integral,
    wigner_negativity_volume,
)


def _brute_force_wigner(
    rho: np.ndarray,
    x_grid: np.ndarray,
    p_grid: np.ndarray,
    *,
    dim_oracle: int = 30,
) -> np.ndarray:
    """Direct oracle evaluating (1/pi) Tr[rho D(alpha) (-1)^n D^dag(alpha)] via expm."""
    dim = rho.shape[0]
    rho_pad = np.zeros((dim_oracle, dim_oracle), dtype=np.complex128)
    rho_pad[:dim, :dim] = rho
    a = annihilation_op(dim_oracle)
    adag = a.T
    parity = np.diag([(-1.0) ** n for n in range(dim_oracle)])
    out = np.zeros((x_grid.size, p_grid.size), dtype=np.float64)
    for ix, x in enumerate(x_grid):
        for ip, p in enumerate(p_grid):
            alpha = (x + 1j * p) / np.sqrt(2.0)
            disp = expm(alpha * adag - np.conj(alpha) * a)
            val = np.trace(rho_pad @ disp @ parity @ disp.conj().T) / np.pi
            assert abs(val.imag) < 1e-12
            out[ix, ip] = float(val.real)
    return out


def test_displaced_parity_wigner_matches_brute_force_oracle() -> None:
    rng = np.random.default_rng(42)
    dim = 5
    mat = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = mat @ mat.conj().T
    rho = rho / np.trace(rho)

    x_grid = np.linspace(-1.0, 1.0, 5)
    p_grid = np.linspace(-1.0, 1.0, 5)
    w_fast = wigner_from_density_matrix(rho, x_grid, p_grid)
    w_oracle = _brute_force_wigner(rho, x_grid, p_grid, dim_oracle=30)
    np.testing.assert_allclose(w_fast, w_oracle, rtol=1e-12, atol=1e-12)


def test_wigner_matches_analytic_gaussian_and_fock_one_negativity() -> None:
    x_grid = np.linspace(-5.0, 5.0, 81)
    p_grid = np.linspace(-5.0, 5.0, 81)

    for mode in (
        ModeInitConfig(kind="vacuum"),
        ModeInitConfig(kind="coherent", alpha_re=0.9, alpha_im=-0.4),
        ModeInitConfig(kind="squeezed_vacuum", r=0.45, phi=0.5),
    ):
        ket = _single_mode_initial_ket(mode, dim=28)
        rho = np.outer(ket, ket.conj())
        w_fock = wigner_from_density_matrix(rho, x_grid, p_grid)

        d0, sig0 = initial_gaussian_moments(InitialStateConfig(modes=(mode,)))
        w_gauss = single_mode_gaussian_wigner_grid(x_grid, p_grid, d0, sig0)
        np.testing.assert_allclose(w_fock, w_gauss, rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(wigner_integral(w_fock, x_grid, p_grid), 1.0, atol=1e-4)
        assert wigner_negativity_volume(w_fock, x_grid, p_grid) < 1e-4

    # Single-photon Fock state |1>: W(0, 0) = -1/pi and N_W > 0.
    rho_1 = np.zeros((4, 4), dtype=np.complex128)
    rho_1[1, 1] = 1.0
    w_1 = wigner_from_density_matrix(rho_1, x_grid, p_grid)
    mid = x_grid.size // 2
    np.testing.assert_allclose(w_1[mid, mid], -1.0 / np.pi, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(wigner_integral(w_1, x_grid, p_grid), 1.0, atol=1e-4)
    assert wigner_negativity_volume(w_1, x_grid, p_grid) > 0.4


def test_fock_and_gaussian_log_negativity_agree_on_tmsv() -> None:
    r = 0.5
    psi = _two_mode_squeezed_vacuum_ket(r, phi=0.2, dim=16).ravel()
    rho = np.outer(psi, psi.conj())
    en_fock = fock_logarithmic_negativity(rho, d_local=16)

    _, sig = initial_gaussian_moments(
        InitialStateConfig(
            modes=(ModeInitConfig(), ModeInitConfig()),
            two_mode_squeeze_r=r,
            two_mode_squeeze_phi=0.2,
        )
    )
    en_gauss = gaussian_logarithmic_negativity(sig)
    np.testing.assert_allclose(en_fock, en_gauss, rtol=1e-4, atol=1e-4)


def test_kerr_nonlinearity_generates_wigner_negativity() -> None:
    cfg = SimulationConfig(
        system=SystemConfig(
            frequencies=(1.0,),
            hopping=((0.0,),),
            single_mode_squeezing=(0.0,),
            two_mode_squeezing=((0.0,),),
            kerr=(1.2,),
            bath_coupling=(1.0,),
        ),
        bath=BathConfig(alpha=0.0, omega_c=1.5, omega_max=4.0, temperature=0.0, n_normal_modes=4),
        initial_state=InitialStateConfig(
            modes=(ModeInitConfig(kind="coherent", alpha_re=1.0, alpha_im=0.0),)
        ),
        time=TimeConfig(t_max=1.2, dt=0.05, tcl2_dt=0.02),
        tedopa=TedopaConfig(chain_length=2),
        mps=MPSConfig(d_system=12, d_bath=2, chi_max=8, eps_trunc=1e-12),
    )
    traj = run_mps_tebd(cfg)
    x_grid = np.linspace(-4.5, 4.5, 51)
    p_grid = np.linspace(-4.5, 4.5, 51)
    w_0 = wigner_from_density_matrix(traj.rho_system[0], x_grid, p_grid)
    w_end = wigner_from_density_matrix(traj.rho_system[-1], x_grid, p_grid)
    assert wigner_negativity_volume(w_0, x_grid, p_grid) < 1e-3
    assert wigner_negativity_volume(w_end, x_grid, p_grid) > 0.1
    assert purity(traj.rho_system[-1]) > 0.999
