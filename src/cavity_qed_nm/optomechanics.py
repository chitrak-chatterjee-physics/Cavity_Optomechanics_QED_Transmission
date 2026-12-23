"""Cavity optomechanics and driven Kerr-cavity models, steady states, and stability.

Follows ``CONVENTIONS.md`` (``hbar = k_B = 1``, ``[x_j, p_k] = i delta_jk``):
- Optomechanics (rotating frame of drive ``omega_L``, ``Delta_0 = omega_c - omega_L``):
  ``H_OM = Delta_0 a^dag a + omega_m b^dag b - g_0 a^dag a (b + b^dag) + i E (a^dag - a)``
- Driven Kerr cavity:
  ``H_Kerr = Delta_0 a^dag a + (chi / 2) a^dag^2 a^2 + i E (a^dag - a)``
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from beartype import beartype
from jaxtyping import Float, jaxtyped
from scipy.linalg import expm

from cavity_qed_nm.config import (
    BathConfig,
    InitialStateConfig,
    MPSConfig,
    SimulationConfig,
    SystemConfig,
    TedopaConfig,
    TimeConfig,
)
from cavity_qed_nm.constants import symplectic_form
from cavity_qed_nm.model import (
    annihilation_op,
    quadrature_ops,
    single_mode_kerr_hamiltonian,
)
from cavity_qed_nm.mps_tebd import (
    MPSTrajectory,
    _build_chain_gates,
    _build_initial_mps,
    moments_from_rho,
)
from cavity_qed_nm.tedopa import ThermofieldTedopaMapping, build_thermofield_tedopa


@dataclass(frozen=True)
class OptomechanicsConfig:
    """Parameters for a two-sided cavity optomechanical system (internal units)."""

    detuning_0: float = 1.0
    omega_m: float = 1.0
    g0: float = 0.01
    drive_amplitude: float = 1.0
    kappa_1: float = 0.1
    kappa_2: float = 0.1
    kappa_int: float = 0.0
    gamma_m: float = 0.005

    def __post_init__(self) -> None:
        if self.omega_m <= 0.0:
            raise ValueError(f"omega_m must be > 0, got {self.omega_m}.")
        if self.g0 < 0.0:
            raise ValueError(f"g0 must be >= 0, got {self.g0}.")
        if self.drive_amplitude < 0.0:
            raise ValueError(f"drive_amplitude must be >= 0, got {self.drive_amplitude}.")
        if self.kappa_1 < 0.0 or self.kappa_2 < 0.0 or self.kappa_int < 0.0:
            raise ValueError("All optical decay rates kappa_1, kappa_2, kappa_int must be >= 0.")
        if self.gamma_m < 0.0:
            raise ValueError(f"gamma_m must be >= 0, got {self.gamma_m}.")

    @property
    def kappa_total(self) -> float:
        """Total optical cavity linewidth ``kappa = kappa_1 + kappa_2 + kappa_int``."""
        return self.kappa_1 + self.kappa_2 + self.kappa_int


@dataclass(frozen=True)
class KerrCavityConfig:
    """Parameters for a two-sided driven Kerr cavity QED mode (internal units)."""

    detuning_0: float = 0.0
    chi: float = 0.8
    drive_amplitude: float = 0.08
    kappa_1: float = 0.1
    kappa_2: float = 0.1
    kappa_int: float = 0.0
    fock_dim: int = 12

    def __post_init__(self) -> None:
        if self.drive_amplitude < 0.0:
            raise ValueError(f"drive_amplitude must be >= 0, got {self.drive_amplitude}.")
        if self.kappa_1 < 0.0 or self.kappa_2 < 0.0 or self.kappa_int < 0.0:
            raise ValueError("All optical decay rates kappa_1, kappa_2, kappa_int must be >= 0.")
        if self.fock_dim < 3:
            raise ValueError(f"fock_dim must be >= 3, got {self.fock_dim}.")

    @property
    def kappa_total(self) -> float:
        """Total optical cavity linewidth ``kappa = kappa_1 + kappa_2 + kappa_int``."""
        return self.kappa_1 + self.kappa_2 + self.kappa_int


@dataclass(frozen=True)
class StabilityReport:
    """Linearized stability analysis around a semiclassical steady state."""

    is_stable: bool
    max_growth_rate: float
    eigenvalues: np.ndarray
    routh_hurwitz_ok: bool


@dataclass(frozen=True)
class OptomechanicsSteadyState:
    """Single real steady-state branch of the cavity optomechanics equations."""

    photon_number: float
    alpha_abs: float
    alpha_complex: complex
    detuning_eff: float
    g_eff: float
    q_s: float
    cooperativity: float
    stability: StabilityReport


def _positive_real_cubic_roots(
    detuning_0: float,
    kappa: float,
    drive: float,
    chi_eff: float,
) -> list[float]:
    """Solve ``[(kappa/2)^2 + (detuning_0 + chi_eff * n)^2] * n = drive^2`` for ``n >= 0``."""
    if drive == 0.0:
        return [0.0]
    if chi_eff == 0.0:
        denom = detuning_0**2 + 0.25 * kappa**2
        if denom == 0.0:
            raise ValueError("Singular linear cavity with detuning_0 == 0 and kappa == 0.")
        return [float((drive**2) / denom)]

    coeffs = np.array(
        [
            chi_eff**2,
            2.0 * chi_eff * detuning_0,
            detuning_0**2 + 0.25 * kappa**2,
            -(drive**2),
        ],
        dtype=np.float64,
    )
    roots = np.roots(coeffs)
    real_pos = sorted(float(r.real) for r in roots if abs(r.imag) < 1e-8 and r.real >= -1e-12)
    return [max(0.0, r) for r in real_pos]


@beartype
def linearized_drift_matrix(
    config: OptomechanicsConfig,
    detuning_eff: float,
    g_eff: float,
) -> Float[np.ndarray, "4 4"]:
    """Construct linearized 4x4 quadrature drift matrix ``A_eff``.

    Allows arbitrary sign of ``detuning_eff`` (both red-detuned ``> 0`` and
    blue-detuned ``< 0`` rotating-frame detunings, as well as bistable upper
    branches).
    """
    d = detuning_eff
    wm = config.omega_m
    h_r = np.array(
        [
            [d, 0.0, -2.0 * g_eff, 0.0],
            [0.0, d, 0.0, 0.0],
            [-2.0 * g_eff, 0.0, wm, 0.0],
            [0.0, 0.0, 0.0, wm],
        ],
        dtype=np.float64,
    )
    a_ham = symplectic_form(2) @ h_r
    damping = np.diag(
        [
            0.5 * config.kappa_total,
            0.5 * config.kappa_total,
            0.5 * config.gamma_m,
            0.5 * config.gamma_m,
        ]
    )
    return np.asarray(a_ham - damping, dtype=np.float64)


@beartype
def check_optomechanics_stability(
    config: OptomechanicsConfig,
    detuning_eff: float,
    g_eff: float,
) -> StabilityReport:
    """Evaluate Routh–Hurwitz and exact eigenvalue stability for ``A_eff``.

    Returns ``is_stable=True`` iff ``max(Re(eigvals(A_eff))) < 0``, together
    with ``max_growth_rate = max(Re(eigvals))`` (positive in unstable
    blue-detuned regimes).
    """
    a_eff = linearized_drift_matrix(config, detuning_eff, g_eff)
    eigvals = np.linalg.eigvals(a_eff)
    max_growth = float(np.max(eigvals.real))

    # Exact Routh–Hurwitz conditions for det(lambda I - A_eff) = sum c_j lambda^j.
    poly = np.poly(a_eff)  # [1, a1, a2, a3, a4]
    a1, a2, a3, a4 = (float(v.real) for v in poly[1:])
    rh_ok = bool(
        a1 > 0.0 and a4 > 0.0 and (a1 * a2 - a3) > 0.0 and (a1 * a2 * a3 - a3**2 - a1**2 * a4) > 0.0
    )
    return StabilityReport(
        is_stable=bool(max_growth < 0.0),
        max_growth_rate=max_growth,
        eigenvalues=eigvals,
        routh_hurwitz_ok=rh_ok,
    )


@beartype
def find_optomechanics_steady_states(
    config: OptomechanicsConfig,
) -> list[OptomechanicsSteadyState]:
    """Find all real semiclassical steady states (1 normal or 3 bistable branches)."""
    chi_eff = -2.0 * (config.g0**2) / config.omega_m
    n_roots = _positive_real_cubic_roots(
        config.detuning_0, config.kappa_total, config.drive_amplitude, chi_eff
    )
    states: list[OptomechanicsSteadyState] = []
    for n_s in n_roots:
        d_eff = config.detuning_0 + chi_eff * n_s
        alpha_c = (
            config.drive_amplitude / (0.5 * config.kappa_total + 1j * d_eff)
            if config.drive_amplitude > 0.0
            else 0.0j
        )
        alpha_abs = float(np.sqrt(n_s))
        g_eff = config.g0 * alpha_abs
        q_s = np.sqrt(2.0) * config.g0 * n_s / config.omega_m
        coop = (
            4.0 * (g_eff**2) / (config.kappa_total * config.gamma_m)
            if (config.kappa_total > 0.0 and config.gamma_m > 0.0)
            else float("inf")
        )
        stab = check_optomechanics_stability(config, d_eff, g_eff)
        states.append(
            OptomechanicsSteadyState(
                photon_number=n_s,
                alpha_abs=alpha_abs,
                alpha_complex=alpha_c,
                detuning_eff=d_eff,
                g_eff=g_eff,
                q_s=q_s,
                cooperativity=coop,
                stability=stab,
            )
        )
    return states


@beartype
def find_kerr_steady_state_photon_numbers(config: KerrCavityConfig) -> list[float]:
    """Find all real semiclassical steady-state intracavity photon numbers ``|alpha_s|^2``."""
    return _positive_real_cubic_roots(
        config.detuning_0, config.kappa_total, config.drive_amplitude, config.chi
    )


@beartype
def linearized_system_config(
    steady: OptomechanicsSteadyState,
    omega_m: float,
    *,
    bath_coupling: tuple[float, float] = (0.0, 1.0),
) -> SystemConfig:
    """Map linearized optomechanical fluctuations directly onto ``SystemConfig``."""
    g = steady.g_eff
    return SystemConfig(
        frequencies=(steady.detuning_eff, omega_m),
        hopping=((0.0, -g), (-g, 0.0)),
        single_mode_squeezing=(0.0, 0.0),
        two_mode_squeezing=((0.0, -g), (-g, 0.0)),
        kerr=(0.0, 0.0),
        bath_coupling=bath_coupling,
    )


@jaxtyped(typechecker=beartype)
def radiation_pressure_pair_hamiltonian(
    g0: float,
    d_cav: int,
    d_mech: int,
) -> Float[np.ndarray, "d2 d2"]:
    """Build exact nonlinear radiation-pressure term ``-g_0 a^dag a (b + b^dag)``."""
    a = annihilation_op(d_cav)
    b = annihilation_op(d_mech)
    n_a = a.T @ a
    q_b = b + b.T
    return np.asarray(-g0 * np.kron(n_a, q_b), dtype=np.float64)


@beartype
def run_optomechanics_mps(
    detuning_0: float,
    omega_m: float,
    g0: float,
    drive_amplitude: float,
    bath: BathConfig,
    initial_state: InitialStateConfig,
    time_cfg: TimeConfig,
    tedopa_cfg: TedopaConfig,
    mps_cfg: MPSConfig,
    *,
    bath_coupling: tuple[float, float] = (0.0, 1.0),
    mapping: ThermofieldTedopaMapping | None = None,
) -> MPSTrajectory:
    """Evolve the full nonlinear single-photon radiation-pressure system via MPS/TEBD.

    Mode 0 is the optical cavity (frequency ``detuning_0``, optional coherent
    drive ``i E (a^dag - a)``) and mode 1 is the mechanical oscillator
    (frequency ``omega_m``) coupled to the structured thermofield-TEDOPA bath.
    """
    sys_cfg = SystemConfig(
        frequencies=(detuning_0 if detuning_0 > 0.0 else 1.0, omega_m),
        hopping=((0.0, 0.0), (0.0, 0.0)),
        single_mode_squeezing=(0.0, 0.0),
        two_mode_squeezing=((0.0, 0.0), (0.0, 0.0)),
        kerr=(0.0, 0.0),
        bath_coupling=bath_coupling,
    )
    sim_cfg = SimulationConfig(
        system=sys_cfg,
        bath=bath,
        initial_state=initial_state,
        time=time_cfg,
        tedopa=tedopa_cfg,
        mps=mps_cfg,
    )
    if mapping is None:
        mapping = build_thermofield_tedopa(bath, tedopa_cfg.chain_length)

    d_s = mps_cfg.d_system
    d_b = mps_cfg.d_bath
    dt = time_cfg.dt
    n_steps = int(np.round(time_cfg.t_max / dt))
    times = np.linspace(0.0, n_steps * dt, n_steps + 1)

    mps, s0, m1 = _build_initial_mps(sim_cfg, mapping)
    m2 = mapping.chain2.length if mapping.chain2 is not None else 0
    s1 = s0 + 1

    # Local 1-site half-step propagators (allowing detuning_0 <= 0 and drive E).
    u1_half_sites: list[np.ndarray] = []
    u1_c1, u2h_c1, u2f_c1 = _build_chain_gates(mapping.chain1, d_b, dt)
    u1_half_sites.extend(u1_c1[::-1])

    a_c = annihilation_op(d_s)
    h_cav = detuning_0 * (a_c.T @ a_c) + 1j * drive_amplitude * (a_c.T - a_c)
    h_mech = single_mode_kerr_hamiltonian(omega_m, 0.0, 0.0, d_s)
    u1_half_sites.append(expm(-0.5j * dt * h_cav))
    u1_half_sites.append(expm(-0.5j * dt * h_mech))

    if mapping.chain2 is not None:
        u1_c2, u2h_c2, u2f_c2 = _build_chain_gates(mapping.chain2, d_b, dt)
        u1_half_sites.extend(u1_c2)
    else:
        u2h_c2, u2f_c2 = [], []

    x_s, _ = quadrature_ops(d_s)
    a_b = annihilation_op(d_b)
    q_b = a_b + a_b.T

    bond_half: dict[int, np.ndarray] = {}
    bond_full: dict[int, np.ndarray] = {}
    for k in range(m1 - 1):
        bond_half[m1 - 2 - k] = u2h_c1[k]
        bond_full[m1 - 2 - k] = u2f_c1[k]
    if mapping.chain1.kappa_0 != 0.0 and bath_coupling[0] != 0.0:
        h_sb1 = mapping.chain1.kappa_0 * bath_coupling[0] * np.kron(q_b, x_s)
        bond_half[m1 - 1] = expm(-0.5j * dt * h_sb1)
        bond_full[m1 - 1] = expm(-1.0j * dt * h_sb1)

    h_rp = radiation_pressure_pair_hamiltonian(g0, d_s, d_s)
    if np.any(h_rp != 0.0):
        bond_half[s0] = expm(-0.5j * dt * h_rp)
        bond_full[s0] = expm(-1.0j * dt * h_rp)

    if mapping.chain2 is not None and mapping.chain2.kappa_0 != 0.0 and bath_coupling[1] != 0.0:
        h_sb2 = mapping.chain2.kappa_0 * bath_coupling[1] * np.kron(x_s, q_b)
        bond_half[s1] = expm(-0.5j * dt * h_sb2)
        bond_full[s1] = expm(-1.0j * dt * h_sb2)
    for k in range(m2 - 1):
        bond_half[s1 + 1 + k] = u2h_c2[k]
        bond_full[s1 + 1 + k] = u2f_c2[k]

    cross_left_half = (
        expm(-0.5j * dt * mapping.chain1.kappa_0 * bath_coupling[1] * np.kron(q_b, x_s))
        if (mapping.chain1.kappa_0 != 0.0 and bath_coupling[1] != 0.0)
        else None
    )
    cross_right_half = (
        expm(-0.5j * dt * mapping.chain2.kappa_0 * bath_coupling[0] * np.kron(x_s, q_b))
        if (
            mapping.chain2 is not None and mapping.chain2.kappa_0 != 0.0 and bath_coupling[0] != 0.0
        )
        else None
    )
    need_cross = (cross_left_half is not None) or (cross_right_half is not None)

    odd_bonds = sorted(b for b in bond_half if b % 2 == 1)
    even_bonds = sorted(b for b in bond_full if b % 2 == 0)

    def _apply_cross_half() -> None:
        if not need_cross:
            return
        mps.swap_adjacent(s0, chi_max=mps_cfg.chi_max, eps_trunc=mps_cfg.eps_trunc)
        if cross_left_half is not None:
            mps.apply_two_site_gate(
                m1 - 1, cross_left_half, chi_max=mps_cfg.chi_max, eps_trunc=mps_cfg.eps_trunc
            )
        if cross_right_half is not None:
            mps.apply_two_site_gate(
                s1, cross_right_half, chi_max=mps_cfg.chi_max, eps_trunc=mps_cfg.eps_trunc
            )
        mps.swap_adjacent(s0, chi_max=mps_cfg.chi_max, eps_trunc=mps_cfg.eps_trunc)

    d_tot_sys = d_s * d_s
    rho_out = np.zeros((n_steps + 1, d_tot_sys, d_tot_sys), dtype=np.complex128)
    d_out = np.zeros((n_steps + 1, 4), dtype=np.float64)
    sig_out = np.zeros((n_steps + 1, 4, 4), dtype=np.float64)
    ent_left = np.zeros(n_steps + 1, dtype=np.float64)
    ent_right = np.zeros(n_steps + 1, dtype=np.float64)
    ent_total = np.zeros(n_steps + 1, dtype=np.float64)
    norms = np.zeros(n_steps + 1, dtype=np.float64)

    def _record(idx: int) -> None:
        rho_s = mps.reduced_density_matrix_block(s0, 2)
        rho_out[idx] = rho_s
        dv, sm = moments_from_rho(rho_s, 2, d_s)
        d_out[idx] = dv
        sig_out[idx] = sm
        sl = mps.entanglement_entropy(m1 - 1)
        sr = mps.entanglement_entropy(s1) if m2 > 0 else 0.0
        ent_left[idx] = sl
        ent_right[idx] = sr
        ent_total[idx] = sl + sr
        norms[idx] = mps.norm()

    _record(0)
    max_chi_seen = mps.max_bond_dim
    for step in range(1, n_steps + 1):
        for site, u1 in enumerate(u1_half_sites):
            mps.apply_one_site_gate(site, u1)
        _apply_cross_half()
        for b in odd_bonds:
            mps.apply_two_site_gate(
                b, bond_half[b], chi_max=mps_cfg.chi_max, eps_trunc=mps_cfg.eps_trunc
            )
        for b in even_bonds:
            mps.apply_two_site_gate(
                b, bond_full[b], chi_max=mps_cfg.chi_max, eps_trunc=mps_cfg.eps_trunc
            )
        for b in reversed(odd_bonds):
            mps.apply_two_site_gate(
                b, bond_half[b], chi_max=mps_cfg.chi_max, eps_trunc=mps_cfg.eps_trunc
            )
        _apply_cross_half()
        for site, u1 in enumerate(u1_half_sites):
            mps.apply_one_site_gate(site, u1)
        max_chi_seen = max(max_chi_seen, mps.max_bond_dim)
        _record(step)

    return MPSTrajectory(
        times=times,
        rho_system=rho_out,
        d=d_out,
        sigma=sig_out,
        entropy_left=ent_left,
        entropy_right=ent_right,
        entropy_total_bath=ent_total,
        max_bond_dim=max_chi_seen,
        cum_trunc_error=mps.cum_trunc_error,
        norms=norms,
    )
