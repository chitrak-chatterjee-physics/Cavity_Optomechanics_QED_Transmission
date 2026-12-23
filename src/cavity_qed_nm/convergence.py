"""Systematic convergence sweeps of Tier 2 TEDOPA-MPS against Tier 1 Gaussian benchmark."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
from beartype import beartype

from cavity_qed_nm.config import MPSConfig, SimulationConfig, TedopaConfig, TimeConfig
from cavity_qed_nm.gaussian import exact_gaussian_normal_mode_evolution
from cavity_qed_nm.mps_tebd import run_mps_tebd
from cavity_qed_nm.tedopa import build_thermofield_tedopa, lieb_robinson_chain_length


@dataclass(frozen=True)
class ConvergencePoint:
    """Error and cost metrics for a single convergence sweep value."""

    param_value: float
    max_d_err: float
    max_sigma_err: float
    final_sigma_err: float
    max_norm_drift: float
    cum_trunc_error: float
    max_bond_dim_used: int
    wall_time_s: float


@dataclass(frozen=True)
class ConvergenceSweep:
    """Results of sweeping one numerical discretization/truncation parameter."""

    param_name: str
    points: tuple[ConvergencePoint, ...]

    @property
    def values(self) -> np.ndarray:
        """Swept parameter values as a 1D float array."""
        return np.array([p.param_value for p in self.points], dtype=np.float64)

    @property
    def max_d_errors(self) -> np.ndarray:
        """Maximum absolute first-moment error over time."""
        return np.array([p.max_d_err for p in self.points], dtype=np.float64)

    @property
    def max_sigma_errors(self) -> np.ndarray:
        """Maximum absolute covariance-matrix error over time."""
        return np.array([p.max_sigma_err for p in self.points], dtype=np.float64)

    @property
    def wall_times(self) -> np.ndarray:
        """Wall-clock runtime in seconds for each sweep point."""
        return np.array([p.wall_time_s for p in self.points], dtype=np.float64)


@dataclass(frozen=True)
class ConvergenceStudy:
    """Aggregated convergence study across ``d_system``, ``d_bath``, ``M``, ``chi_max``, ``dt``."""

    base_config: SimulationConfig
    lieb_robinson_m: int
    sweeps: dict[str, ConvergenceSweep]


def _evaluate_point(
    cfg: SimulationConfig,
    param_value: float,
    *,
    mapping_cache: dict[int, object],
) -> ConvergencePoint:
    m_len = cfg.tedopa.chain_length
    if m_len not in mapping_cache:
        mapping_cache[m_len] = build_thermofield_tedopa(cfg.bath, m_len)
    mapping = mapping_cache[m_len]

    n_steps = int(np.round(cfg.time.t_max / cfg.time.dt))
    times = np.linspace(0.0, n_steps * cfg.time.dt, n_steps + 1)
    exact = exact_gaussian_normal_mode_evolution(cfg, times)

    t0 = time.perf_counter()
    mps = run_mps_tebd(cfg, mapping=mapping)  # type: ignore[arg-type]
    elapsed = time.perf_counter() - t0

    d_err = float(np.max(np.abs(mps.d - exact.d)))
    sig_err_all = np.abs(mps.sigma - exact.sigma)
    sig_err = float(np.max(sig_err_all))
    sig_final = float(np.max(sig_err_all[-1]))
    norm_drift = float(np.max(np.abs(mps.norms - 1.0)))

    return ConvergencePoint(
        param_value=float(param_value),
        max_d_err=d_err,
        max_sigma_err=sig_err,
        final_sigma_err=sig_final,
        max_norm_drift=norm_drift,
        cum_trunc_error=mps.cum_trunc_error,
        max_bond_dim_used=mps.max_bond_dim,
        wall_time_s=elapsed,
    )


@beartype
def run_convergence_study(
    base_config: SimulationConfig,
    *,
    d_system_values: tuple[int, ...] = (5, 6, 7, 8),
    d_bath_values: tuple[int, ...] = (2, 3, 4, 5),
    chain_lengths: tuple[int, ...] = (4, 6, 8, 10),
    chi_max_values: tuple[int, ...] = (4, 8, 16, 24),
    dt_values: tuple[float, ...] = (0.1, 0.05, 0.025),
) -> ConvergenceStudy:
    """Run one-factor-at-a-time convergence sweeps against the exact Gaussian benchmark.

    Parameters
    ----------
    base_config : SimulationConfig
        Baseline Gaussian configuration (must satisfy ``system.is_gaussian``).
    d_system_values : tuple[int, ...]
        System local Fock cutoffs to sweep.
    d_bath_values : tuple[int, ...]
        Bath chain local Fock cutoffs to sweep.
    chain_lengths : tuple[int, ...]
        TEDOPA chain lengths ``M`` per bath chain to sweep.
    chi_max_values : tuple[int, ...]
        MPS maximum bond dimensions to sweep.
    dt_values : tuple[float, ...]
        TEBD time steps to sweep (internal units).

    Returns
    -------
    ConvergenceStudy
        Structured error and cost metrics for every swept parameter.
    """
    if not base_config.system.is_gaussian:
        raise ValueError("Convergence study against exact Gaussian requires chi_j == 0.")

    mapping_cache: dict[int, object] = {}
    sweeps: dict[str, ConvergenceSweep] = {}

    if d_system_values:
        pts = tuple(
            _evaluate_point(
                replace(base_config, mps=replace(base_config.mps, d_system=d_s)),
                float(d_s),
                mapping_cache=mapping_cache,
            )
            for d_s in d_system_values
        )
        sweeps["d_system"] = ConvergenceSweep(param_name="d_system", points=pts)

    if d_bath_values:
        pts = tuple(
            _evaluate_point(
                replace(base_config, mps=replace(base_config.mps, d_bath=d_b)),
                float(d_b),
                mapping_cache=mapping_cache,
            )
            for d_b in d_bath_values
        )
        sweeps["d_bath"] = ConvergenceSweep(param_name="d_bath", points=pts)

    if chain_lengths:
        pts = tuple(
            _evaluate_point(
                replace(base_config, tedopa=TedopaConfig(chain_length=m)),
                float(m),
                mapping_cache=mapping_cache,
            )
            for m in chain_lengths
        )
        sweeps["chain_length"] = ConvergenceSweep(param_name="chain_length", points=pts)

    if chi_max_values:
        pts = tuple(
            _evaluate_point(
                replace(base_config, mps=MPSConfig(**{**base_config.mps.__dict__, "chi_max": chi})),
                float(chi),
                mapping_cache=mapping_cache,
            )
            for chi in chi_max_values
        )
        sweeps["chi_max"] = ConvergenceSweep(param_name="chi_max", points=pts)

    if dt_values:
        pts = tuple(
            _evaluate_point(
                replace(
                    base_config,
                    time=TimeConfig(
                        t_max=base_config.time.t_max,
                        dt=dt,
                        tcl2_dt=min(base_config.time.tcl2_dt, dt),
                    ),
                ),
                float(dt),
                mapping_cache=mapping_cache,
            )
            for dt in dt_values
        )
        sweeps["dt"] = ConvergenceSweep(param_name="dt", points=pts)

    m_lr = lieb_robinson_chain_length(base_config.bath.omega_max, base_config.time.t_max)
    return ConvergenceStudy(base_config=base_config, lieb_robinson_m=m_lr, sweeps=sweeps)
