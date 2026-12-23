"""Typed configuration dataclasses and YAML loader.

All parameter values are in internal natural units (``hbar = k_B = 1``)
documented in ``CONVENTIONS.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class SystemConfig:
    """Parameters for an ``N``-mode coupled bosonic system.

    Attributes
    ----------
    frequencies : tuple[float, ...]
        Bare mode frequencies ``omega_j`` (internal energy units).
    hopping : tuple[tuple[float, ...], ...]
        Symmetric hopping matrix ``J_ij`` with zero diagonal.
    single_mode_squeezing : tuple[float, ...]
        Single-mode squeezing strengths ``g_j`` for ``(g_j/2)(a_j^2 + a_j^dag^2)``.
    two_mode_squeezing : tuple[tuple[float, ...], ...]
        Symmetric two-mode squeezing matrix ``lambda_jk`` with zero diagonal.
    kerr : tuple[float, ...]
        Normal-ordered Kerr strengths ``chi_j`` for ``(chi_j/2) a_j^dag^2 a_j^2``.
    bath_coupling : tuple[float, ...]
        Linear coupling weights ``c_j`` in ``A_S = sum_j c_j x_j``.
    """

    frequencies: tuple[float, ...] = (1.0, 1.1)
    hopping: tuple[tuple[float, ...], ...] = ((0.0, 0.15), (0.15, 0.0))
    single_mode_squeezing: tuple[float, ...] = (0.0, 0.0)
    two_mode_squeezing: tuple[tuple[float, ...], ...] = ((0.0, 0.0), (0.0, 0.0))
    kerr: tuple[float, ...] = (0.0, 0.0)
    bath_coupling: tuple[float, ...] = (1.0, 0.0)

    def __post_init__(self) -> None:
        n = len(self.frequencies)
        if n < 1:
            raise ValueError("System must have at least 1 mode.")
        if any(w <= 0.0 for w in self.frequencies):
            raise ValueError(f"All frequencies must be positive, got {self.frequencies}.")
        if len(self.single_mode_squeezing) != n:
            raise ValueError("single_mode_squeezing length must match frequencies.")
        if len(self.kerr) != n:
            raise ValueError("kerr length must match frequencies.")
        if len(self.bath_coupling) != n:
            raise ValueError("bath_coupling length must match frequencies.")
        j_mat = np.asarray(self.hopping, dtype=np.float64)
        l_mat = np.asarray(self.two_mode_squeezing, dtype=np.float64)
        if j_mat.shape != (n, n):
            raise ValueError(f"hopping must have shape ({n}, {n}), got {j_mat.shape}.")
        if l_mat.shape != (n, n):
            raise ValueError(f"two_mode_squeezing must have shape ({n}, {n}), got {l_mat.shape}.")
        if not np.allclose(j_mat, j_mat.T, atol=1e-12):
            raise ValueError("hopping matrix must be symmetric.")
        if not np.allclose(l_mat, l_mat.T, atol=1e-12):
            raise ValueError("two_mode_squeezing matrix must be symmetric.")
        if not np.allclose(np.diag(j_mat), 0.0, atol=1e-12):
            raise ValueError("hopping diagonal must be zero.")
        if not np.allclose(np.diag(l_mat), 0.0, atol=1e-12):
            raise ValueError("two_mode_squeezing diagonal must be zero.")

    @property
    def n_modes(self) -> int:
        """Number of bosonic system modes ``N``."""
        return len(self.frequencies)

    @property
    def is_gaussian(self) -> bool:
        """Whether all Kerr nonlinearities vanish (``chi_j == 0``)."""
        return all(chi == 0.0 for chi in self.kerr)


@dataclass(frozen=True)
class BathConfig:
    """Ohmic-family structured bosonic bath parameters.

    Spectral density: ``J(omega) = alpha * omega * (omega / omega_c)^(s - 1) * exp(-omega / omega_c)``
    truncated on ``[0, omega_max]``.
    """

    alpha: float = 0.05
    omega_c: float = 2.0
    ohmicity: float = 1.0
    omega_max: float = 8.0
    temperature: float = 0.5
    n_quad_grid: int = 2000
    n_normal_modes: int = 120

    def __post_init__(self) -> None:
        if self.alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {self.alpha}.")
        if self.omega_c <= 0.0:
            raise ValueError(f"omega_c must be > 0, got {self.omega_c}.")
        if self.ohmicity <= 0.0:
            raise ValueError(f"ohmicity s must be > 0, got {self.ohmicity}.")
        if self.omega_max <= 0.0:
            raise ValueError(f"omega_max must be > 0, got {self.omega_max}.")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}.")
        if self.n_quad_grid < 16:
            raise ValueError(f"n_quad_grid must be >= 16, got {self.n_quad_grid}.")
        if self.n_normal_modes < 1:
            raise ValueError(f"n_normal_modes must be >= 1, got {self.n_normal_modes}.")


@dataclass(frozen=True)
class ModeInitConfig:
    """Single-mode Gaussian initial state specification."""

    kind: str = "vacuum"
    alpha_re: float = 0.0
    alpha_im: float = 0.0
    r: float = 0.0
    phi: float = 0.0
    n_th: float = 0.0

    def __post_init__(self) -> None:
        allowed = {"vacuum", "coherent", "squeezed_vacuum", "thermal"}
        if self.kind not in allowed:
            raise ValueError(f"Unknown mode initial state kind {self.kind!r}; expected {allowed}.")
        if self.r < 0.0:
            raise ValueError(f"Squeezing parameter r must be >= 0, got {self.r}.")
        if self.n_th < 0.0:
            raise ValueError(f"Thermal occupation n_th must be >= 0, got {self.n_th}.")


@dataclass(frozen=True)
class InitialStateConfig:
    """System initial state configuration."""

    modes: tuple[ModeInitConfig, ...] = (ModeInitConfig(), ModeInitConfig())
    two_mode_squeeze_r: float = 0.0
    two_mode_squeeze_phi: float = 0.0

    def __post_init__(self) -> None:
        if self.two_mode_squeeze_r < 0.0:
            raise ValueError(f"two_mode_squeeze_r must be >= 0, got {self.two_mode_squeeze_r}.")


@dataclass(frozen=True)
class TimeConfig:
    """Time discretization parameters (internal time units)."""

    t_max: float = 6.0
    dt: float = 0.05
    tcl2_dt: float = 0.01

    def __post_init__(self) -> None:
        if self.t_max <= 0.0:
            raise ValueError(f"t_max must be > 0, got {self.t_max}.")
        if self.dt <= 0.0 or self.dt > self.t_max:
            raise ValueError(f"dt must satisfy 0 < dt <= t_max, got dt={self.dt}.")
        if self.tcl2_dt <= 0.0 or self.tcl2_dt > self.dt:
            raise ValueError(f"tcl2_dt must satisfy 0 < tcl2_dt <= dt, got tcl2_dt={self.tcl2_dt}.")


@dataclass(frozen=True)
class TedopaConfig:
    """TEDOPA chain discretization configuration."""

    chain_length: int = 24

    def __post_init__(self) -> None:
        if self.chain_length < 2:
            raise ValueError(f"chain_length must be >= 2, got {self.chain_length}.")


@dataclass(frozen=True)
class MPSConfig:
    """MPS / TEBD truncation parameters."""

    d_system: int = 10
    d_bath: int = 4
    chi_max: int = 32
    eps_trunc: float = 1e-10

    def __post_init__(self) -> None:
        if self.d_system < 2 or self.d_bath < 2:
            raise ValueError("Local Fock cutoffs d_system and d_bath must be >= 2.")
        if self.chi_max < 1:
            raise ValueError(f"chi_max must be >= 1, got {self.chi_max}.")
        if self.eps_trunc < 0.0:
            raise ValueError(f"eps_trunc must be >= 0, got {self.eps_trunc}.")


@dataclass(frozen=True)
class WignerGridConfig:
    """Phase-space grid for single-mode Wigner function evaluation."""

    x_lim: float = 4.5
    p_lim: float = 4.5
    n_grid: int = 61

    def __post_init__(self) -> None:
        if self.x_lim <= 0.0 or self.p_lim <= 0.0:
            raise ValueError("x_lim and p_lim must be > 0.")
        if self.n_grid < 5:
            raise ValueError("n_grid must be >= 5.")


@dataclass(frozen=True)
class SimulationConfig:
    """Top-level configuration aggregating all pipeline sections."""

    seed: int = 0
    system: SystemConfig = field(default_factory=SystemConfig)
    bath: BathConfig = field(default_factory=BathConfig)
    initial_state: InitialStateConfig = field(default_factory=InitialStateConfig)
    time: TimeConfig = field(default_factory=TimeConfig)
    tedopa: TedopaConfig = field(default_factory=TedopaConfig)
    mps: MPSConfig = field(default_factory=MPSConfig)
    wigner: WignerGridConfig = field(default_factory=WignerGridConfig)

    def __post_init__(self) -> None:
        if len(self.initial_state.modes) != self.system.n_modes:
            raise ValueError(
                f"Expected {self.system.n_modes} mode initial states, "
                f"got {len(self.initial_state.modes)}."
            )


def _as_nested_tuple(matrix: list[list[float]]) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(float(v) for v in row) for row in matrix)


def load_config(path: Path | str) -> SimulationConfig:
    """Load a ``SimulationConfig`` from a YAML file.

    Parameters
    ----------
    path : Path | str
        Path to a YAML configuration file.

    Returns
    -------
    SimulationConfig
        Validated immutable simulation configuration.
    """
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    sys_raw = raw.get("system", {})
    init_raw = raw.get("initial_state", {})
    modes = tuple(ModeInitConfig(**m) for m in init_raw.get("modes", []))

    return SimulationConfig(
        seed=int(raw.get("seed", 0)),
        system=SystemConfig(
            frequencies=tuple(float(v) for v in sys_raw["frequencies"]),
            hopping=_as_nested_tuple(sys_raw["hopping"]),
            single_mode_squeezing=tuple(float(v) for v in sys_raw["single_mode_squeezing"]),
            two_mode_squeezing=_as_nested_tuple(sys_raw["two_mode_squeezing"]),
            kerr=tuple(float(v) for v in sys_raw["kerr"]),
            bath_coupling=tuple(float(v) for v in sys_raw["bath_coupling"]),
        ),
        bath=BathConfig(**raw.get("bath", {})),
        initial_state=InitialStateConfig(
            modes=modes,
            two_mode_squeeze_r=float(init_raw.get("two_mode_squeeze_r", 0.0)),
            two_mode_squeeze_phi=float(init_raw.get("two_mode_squeeze_phi", 0.0)),
        ),
        time=TimeConfig(**raw.get("time", {})),
        tedopa=TedopaConfig(**raw.get("tedopa", {})),
        mps=MPSConfig(**raw.get("mps", {})),
        wigner=WignerGridConfig(**raw.get("wigner", {})),
    )
