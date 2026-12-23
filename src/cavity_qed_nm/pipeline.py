"""End-to-end two-tier workflow runner combining Gaussian, divisibility, and MPS/TEBD."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from beartype import beartype

from cavity_qed_nm.config import SimulationConfig
from cavity_qed_nm.divisibility import (
    DivisibilityDiagnostics,
    divisibility_from_generators,
    divisibility_from_maps,
)
from cavity_qed_nm.gaussian import (
    GaussianTrajectory,
    TCL2Trajectory,
    exact_gaussian_normal_mode_evolution,
    solve_tcl2,
)
from cavity_qed_nm.mps_tebd import MPSTrajectory, partial_trace_mode, run_mps_tebd
from cavity_qed_nm.observables import wigner_from_density_matrix, wigner_negativity_volume
from cavity_qed_nm.tedopa import ThermofieldTedopaMapping, build_thermofield_tedopa


@dataclass(frozen=True)
class PipelineResult:
    """Aggregated outputs of the full two-tier non-Markovian workflow."""

    config: SimulationConfig
    exact_gaussian: GaussianTrajectory | None
    tcl2: TCL2Trajectory | None
    divisibility_exact: DivisibilityDiagnostics | None
    divisibility_tcl2: DivisibilityDiagnostics | None
    tedopa: ThermofieldTedopaMapping
    mps: MPSTrajectory
    wigner_negativity_mode0: np.ndarray
    wigner_negativity_mode1: np.ndarray | None


@beartype
def run_pipeline(
    config: SimulationConfig,
    *,
    run_mps: bool = True,
    compute_wigner_negativity: bool = True,
) -> PipelineResult:
    """Run the 6-step two-tier workflow specified in ``CONVENTIONS.md``.

    When ``config.system.is_gaussian`` is ``True``, executes Tier 1 (exact
    normal-mode Gaussian dynamics, TCL2, and both exact and TCL2 divisibility
    witnesses). When ``chi_j != 0``, Tier 1 runs on the corresponding
    ``chi = 0`` reference system to provide the Gaussian divisibility witness
    alongside the non-Gaussian Tier 2 MPS/TEBD Wigner negativity and entropy.
    """
    n_steps = int(np.round(config.time.t_max / config.time.dt))
    times = np.linspace(0.0, n_steps * config.time.dt, n_steps + 1)

    if config.system.is_gaussian:
        gauss_cfg = config
    else:
        from dataclasses import replace

        gauss_sys = replace(config.system, kerr=tuple(0.0 for _ in config.system.kerr))
        gauss_cfg = replace(config, system=gauss_sys)

    exact_gauss = exact_gaussian_normal_mode_evolution(gauss_cfg, times)
    tcl2 = solve_tcl2(gauss_cfg, times)
    div_exact = divisibility_from_maps(exact_gauss.times, exact_gauss.x_map, exact_gauss.y_map)
    div_tcl2 = divisibility_from_generators(tcl2.times, tcl2.drift, tcl2.diffusion)

    tedopa = build_thermofield_tedopa(config.bath, config.tedopa.chain_length)
    if not run_mps:
        empty = np.zeros(0, dtype=np.float64)
        dummy_mps = MPSTrajectory(
            times=empty,
            rho_system=np.zeros((0, 0, 0), dtype=np.complex128),
            d=np.zeros((0, 0), dtype=np.float64),
            sigma=np.zeros((0, 0, 0), dtype=np.float64),
            entropy_left=empty,
            entropy_right=empty,
            entropy_total_bath=empty,
            max_bond_dim=0,
            cum_trunc_error=0.0,
            norms=empty,
        )
        return PipelineResult(
            config=config,
            exact_gaussian=exact_gauss,
            tcl2=tcl2,
            divisibility_exact=div_exact,
            divisibility_tcl2=div_tcl2,
            tedopa=tedopa,
            mps=dummy_mps,
            wigner_negativity_mode0=empty,
            wigner_negativity_mode1=None,
        )

    mps = run_mps_tebd(config, mapping=tedopa)
    nt = mps.times.shape[0]
    neg0 = np.zeros(nt, dtype=np.float64)
    neg1: np.ndarray | None = np.zeros(nt, dtype=np.float64) if config.system.n_modes == 2 else None

    if compute_wigner_negativity:
        x_grid = np.linspace(-config.wigner.x_lim, config.wigner.x_lim, config.wigner.n_grid)
        p_grid = np.linspace(-config.wigner.p_lim, config.wigner.p_lim, config.wigner.n_grid)
        d_s = config.mps.d_system
        for i in range(nt):
            rho_i = mps.rho_system[i]
            if config.system.n_modes == 1:
                w0 = wigner_from_density_matrix(rho_i, x_grid, p_grid)
                neg0[i] = wigner_negativity_volume(w0, x_grid, p_grid)
            else:
                rho0 = partial_trace_mode(rho_i, d_s, keep_mode=0)
                rho1 = partial_trace_mode(rho_i, d_s, keep_mode=1)
                w0 = wigner_from_density_matrix(rho0, x_grid, p_grid)
                w1 = wigner_from_density_matrix(rho1, x_grid, p_grid)
                neg0[i] = wigner_negativity_volume(w0, x_grid, p_grid)
                assert neg1 is not None
                neg1[i] = wigner_negativity_volume(w1, x_grid, p_grid)

    return PipelineResult(
        config=config,
        exact_gaussian=exact_gauss,
        tcl2=tcl2,
        divisibility_exact=div_exact,
        divisibility_tcl2=div_tcl2,
        tedopa=tedopa,
        mps=mps,
        wigner_negativity_mode0=neg0,
        wigner_negativity_mode1=neg1,
    )
