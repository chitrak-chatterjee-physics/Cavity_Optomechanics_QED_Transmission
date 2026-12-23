"""Tier 2: Pure-state finite-temperature MPS / TEBD solver for TEDOPA chains.

Implements 2nd-order symmetric Suzuki–Trotter TEBD using a site-tensor MPS
with an explicit orthogonality center (avoiding division by tiny singular
values). Supports:

- General ``N = 1`` or ``N = 2`` bosonic system modes with arbitrary hopping,
  single/two-mode squeezing, and normal-ordered Kerr nonlinearity ``chi_j``.
- Zero-temperature (``Chain1 - System``) and finite-temperature thermofield
  purified (``Chain1 - System - Chain2``) TEDOPA geometries.
- Arbitrary linear bath coupling ``A_S = sum_j c_j x_j`` (using exact symmetric
  SWAP brackets whenever cross-bond couplings are nonzero).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from beartype import beartype
from jaxtyping import Complex, Float, jaxtyped
from scipy.linalg import expm

from cavity_qed_nm.config import ModeInitConfig, MPSConfig, SimulationConfig
from cavity_qed_nm.constants import assert_real_residual
from cavity_qed_nm.model import (
    annihilation_op,
    pair_interaction_hamiltonian,
    quadrature_ops,
    single_mode_kerr_hamiltonian,
)
from cavity_qed_nm.tedopa import TedopaChain, ThermofieldTedopaMapping, build_thermofield_tedopa


def _single_mode_initial_ket(mode: ModeInitConfig, dim: int) -> Complex[np.ndarray, " d"]:
    """Construct normalized single-mode pure initial ket in truncated Fock basis."""
    ket = np.zeros(dim, dtype=np.complex128)
    if mode.kind == "vacuum":
        ket[0] = 1.0
    elif mode.kind == "coherent":
        alpha = mode.alpha_re + 1j * mode.alpha_im
        a = annihilation_op(dim)
        gen = alpha * a.T - np.conj(alpha) * a
        ket = expm(gen)[:, 0]
    elif mode.kind == "squeezed_vacuum":
        z = mode.r * np.exp(1j * mode.phi)
        a = annihilation_op(dim)
        adag = a.T
        gen = 0.5 * (np.conj(z) * (a @ a) - z * (adag @ adag))
        ket = expm(gen)[:, 0]
    else:
        raise ValueError(
            f"MPS pure-state solver does not support mixed mode kind {mode.kind!r}; "
            "use vacuum, coherent, or squeezed_vacuum."
        )
    ket = ket / np.linalg.norm(ket)
    return ket


def _two_mode_squeezed_vacuum_ket(
    r: float,
    phi: float,
    dim: int,
) -> Complex[np.ndarray, "d d"]:
    """Construct two-mode squeezed vacuum ket ``|TMSV(r, phi)>`` of shape ``(dim, dim)``."""
    t = np.tanh(r) * np.exp(1j * phi)
    coeffs = np.array([((-t) ** n) / np.cosh(r) for n in range(dim)], dtype=np.complex128)
    coeffs = coeffs / np.linalg.norm(coeffs)
    return np.diag(coeffs)


class MPS:
    """Open-boundary Matrix Product State with tracked orthogonality center.

    Each site tensor ``tensors[j]`` has shape ``(chi_left, d_j, chi_right)``.
    ``bond_schmidt[b]`` stores the normalized singular values on bond
    ``(b, b + 1)`` from the most recent SVD sweep across that bond.
    """

    def __init__(
        self,
        tensors: list[Complex[np.ndarray, "chi_l d chi_r"]],
        *,
        center: int = 0,
    ) -> None:
        self.tensors = [np.asarray(t, dtype=np.complex128) for t in tensors]
        self.length = len(self.tensors)
        self.center = center
        self.bond_schmidt: list[np.ndarray] = [
            np.array([1.0], dtype=np.float64) for _ in range(max(0, self.length - 1))
        ]
        self.cum_trunc_error: float = 0.0

    @classmethod
    def from_product_state(cls, kets: list[np.ndarray]) -> MPS:
        """Build a bond-dimension-1 product-state MPS from local kets."""
        tensors = [np.asarray(k, dtype=np.complex128).reshape(1, len(k), 1) for k in kets]
        mps = cls(tensors, center=0)
        for j in range(mps.length - 1):
            mps.move_center(j + 1)
        mps.move_center(0)
        return mps

    @property
    def bond_dims(self) -> list[int]:
        """Current bond dimensions between adjacent sites."""
        return [int(self.tensors[j].shape[2]) for j in range(self.length - 1)]

    @property
    def max_bond_dim(self) -> int:
        """Maximum bond dimension across the chain."""
        return max(self.bond_dims, default=1)

    def norm(self) -> float:
        """Compute exact norm of the state from the tensor at the orthogonality center."""
        return float(np.linalg.norm(self.tensors[self.center]))

    def move_center(self, target: int) -> None:
        """Shift orthogonality center to ``target`` using QR decompositions."""
        if not (0 <= target < self.length):
            raise ValueError(f"target {target} out of bounds for length {self.length}.")
        while self.center < target:
            j = self.center
            t = self.tensors[j]
            chi_l, d_j, chi_r = t.shape
            q, r = np.linalg.qr(t.reshape(chi_l * d_j, chi_r), mode="reduced")
            new_chi = q.shape[1]
            self.tensors[j] = q.reshape(chi_l, d_j, new_chi)
            self.tensors[j + 1] = np.tensordot(r, self.tensors[j + 1], axes=(1, 0))
            self.center += 1
        while self.center > target:
            j = self.center
            t = self.tensors[j]
            chi_l, d_j, chi_r = t.shape
            q, r = np.linalg.qr(t.reshape(chi_l, d_j * chi_r).T, mode="reduced")
            new_chi = q.shape[1]
            self.tensors[j] = q.T.reshape(new_chi, d_j, chi_r)
            self.tensors[j - 1] = np.tensordot(self.tensors[j - 1], r.T, axes=(2, 0))
            self.center -= 1

    def apply_one_site_gate(self, site: int, gate: np.ndarray) -> None:
        """Apply a local unitary operator ``gate`` of shape ``(d, d)`` at ``site``."""
        self.tensors[site] = np.einsum("ab,ibj->iaj", gate, self.tensors[site])

    def apply_two_site_gate(
        self,
        left_site: int,
        gate: np.ndarray,
        *,
        chi_max: int,
        eps_trunc: float,
    ) -> None:
        """Apply a two-site gate on ``(left_site, left_site + 1)`` with SVD truncation.

        Parameters
        ----------
        left_site : int
            Left site index of the adjacent bond.
        gate : np.ndarray
            Matrix of shape ``(d_l * d_r, d_l * d_r)`` acting in ``kron(left, right)`` order.
        chi_max : int
            Maximum retained bond dimension.
        eps_trunc : float
            Singular-value truncation threshold (relative to unit norm).
        """
        j = left_site
        if self.center not in (j, j + 1):
            self.move_center(j)
        t_l = self.tensors[j]
        t_r = self.tensors[j + 1]
        chi_l, d_l, _ = t_l.shape
        _, d_r, chi_r = t_r.shape

        theta = np.tensordot(t_l, t_r, axes=(2, 0))  # (chi_l, d_l, d_r, chi_r)
        theta_mat = theta.transpose(1, 2, 0, 3).reshape(d_l * d_r, chi_l * chi_r)
        theta_new = (gate @ theta_mat).reshape(d_l, d_r, chi_l, chi_r).transpose(2, 0, 1, 3)

        u, s, vh = np.linalg.svd(theta_new.reshape(chi_l * d_l, d_r * chi_r), full_matrices=False)
        keep = int(np.sum(s > eps_trunc))
        keep = max(1, min(keep, chi_max, s.shape[0]))
        if keep < s.shape[0]:
            self.cum_trunc_error += float(np.sum(s[keep:] ** 2))
        s_kept = s[:keep]
        s_norm = float(np.linalg.norm(s_kept))
        self.bond_schmidt[j] = s_kept / s_norm if s_norm > 0.0 else s_kept

        self.tensors[j] = u[:, :keep].reshape(chi_l, d_l, keep)
        self.tensors[j + 1] = (s_kept[:, None] * vh[:keep, :]).reshape(keep, d_r, chi_r)
        self.center = j + 1

    def swap_adjacent(self, left_site: int, *, chi_max: int, eps_trunc: float) -> None:
        """Apply an exact SWAP gate across adjacent sites ``(left_site, left_site + 1)``."""
        d_l = self.tensors[left_site].shape[1]
        d_r = self.tensors[left_site + 1].shape[1]
        if d_l != d_r:
            raise ValueError(f"SWAP requires equal local dimensions, got {d_l} and {d_r}.")
        swap_t = np.eye(d_l * d_r, dtype=np.complex128).reshape(d_l, d_r, d_l, d_r)
        swap = swap_t.transpose(1, 0, 2, 3).reshape(d_l * d_r, d_l * d_r)
        self.apply_two_site_gate(left_site, swap, chi_max=chi_max, eps_trunc=eps_trunc)

    def entanglement_entropy(self, bond: int) -> float:
        """Compute von Neumann entanglement entropy ``-sum p_k ln p_k`` at ``bond``."""
        if not (0 <= bond < self.length - 1):
            raise ValueError(f"bond {bond} out of range for length {self.length}.")
        # Compute fresh SVD at the requested bond for exactness.
        self.move_center(bond)
        t = self.tensors[bond]
        chi_l, d_l, chi_r = t.shape
        s = np.linalg.svd(t.reshape(chi_l * d_l, chi_r), compute_uv=False)
        norm_sq = float(np.sum(s * s))
        if norm_sq <= 0.0:
            return 0.0
        p = (s * s) / norm_sq
        p = p[p > 1e-15]
        return float(-np.sum(p * np.log(p)))

    def reduced_density_matrix_block(
        self,
        start_site: int,
        n_sites: int,
    ) -> Complex[np.ndarray, "d d"]:
        """Extract normalized reduced density matrix for contiguous sites ``[start, start+n)``."""
        if n_sites not in (1, 2):
            raise ValueError(f"Only n_sites=1 or 2 supported, got {n_sites}.")
        self.move_center(start_site)
        if n_sites == 1:
            t = self.tensors[start_site]
            rho = np.einsum("iaj,ibj->ab", t, t.conj())
        else:
            theta = np.tensordot(
                self.tensors[start_site], self.tensors[start_site + 1], axes=(2, 0)
            )
            d0, d1 = theta.shape[1], theta.shape[2]
            rho = np.einsum("labr,lcdr->abcd", theta, theta.conj()).reshape(d0 * d1, d0 * d1)
        tr = float(assert_real_residual(np.trace(rho), name="rho_trace"))
        if tr <= 0.0:
            raise ValueError("Reduced density matrix has non-positive trace.")
        rho = rho / tr
        return np.asarray(0.5 * (rho + rho.conj().T), dtype=np.complex128)


@dataclass(frozen=True)
class MPSTrajectory:
    """Output trajectory from TEBD evolution of the system + TEDOPA bath MPS."""

    times: Float[np.ndarray, " nt"]
    rho_system: Complex[np.ndarray, "nt ds ds"]
    d: Float[np.ndarray, "nt dim"]
    sigma: Float[np.ndarray, "nt dim dim"]
    entropy_left: Float[np.ndarray, " nt"]
    entropy_right: Float[np.ndarray, " nt"]
    entropy_total_bath: Float[np.ndarray, " nt"]
    max_bond_dim: int
    cum_trunc_error: float
    norms: Float[np.ndarray, " nt"]


@jaxtyped(typechecker=beartype)
def moments_from_rho(
    rho: Complex[np.ndarray, "d d"],
    n_modes: int,
    d_local: int,
) -> tuple[Float[np.ndarray, " dim"], Float[np.ndarray, "dim dim"]]:
    """Compute first moments ``d = <R>`` and covariance ``sigma`` from ``rho_S``."""
    x1, p1 = quadrature_ops(d_local)
    eye = np.eye(d_local, dtype=np.complex128)
    ops: list[np.ndarray] = []
    for j in range(n_modes):
        for q_op in (x1, p1):
            factors = [eye] * n_modes
            factors[j] = q_op
            mat: np.ndarray = factors[0]
            for f in factors[1:]:
                mat = np.kron(mat, f)
            ops.append(mat)

    dim = 2 * n_modes
    d_vec = np.zeros(dim, dtype=np.float64)
    for a in range(dim):
        d_vec[a] = float(assert_real_residual(np.trace(rho @ ops[a]), name=f"d[{a}]"))

    sigma = np.zeros((dim, dim), dtype=np.float64)
    for a in range(dim):
        da = ops[a] - d_vec[a] * np.eye(rho.shape[0], dtype=np.complex128)
        for b in range(a, dim):
            db = ops[b] - d_vec[b] * np.eye(rho.shape[0], dtype=np.complex128)
            val = 0.5 * np.trace(rho @ (da @ db + db @ da))
            rval = float(assert_real_residual(val, name=f"sigma[{a},{b}]"))
            sigma[a, b] = rval
            sigma[b, a] = rval
    return d_vec, sigma


@jaxtyped(typechecker=beartype)
def partial_trace_mode(
    rho_two_mode: Complex[np.ndarray, "d2 d2"],
    d_local: int,
    keep_mode: int,
) -> Complex[np.ndarray, "d d"]:
    """Trace out one mode from a two-mode density matrix ``rho`` of shape ``(d^2, d^2)``."""
    tensor = rho_two_mode.reshape(d_local, d_local, d_local, d_local)
    if keep_mode == 0:
        rho_m = np.einsum("abcb->ac", tensor)
    elif keep_mode == 1:
        rho_m = np.einsum("abac->bc", tensor)
    else:
        raise ValueError(f"keep_mode must be 0 or 1, got {keep_mode}.")
    return np.asarray(0.5 * (rho_m + rho_m.conj().T), dtype=np.complex128)


def _build_initial_mps(
    config: SimulationConfig,
    mapping: ThermofieldTedopaMapping,
) -> tuple[MPS, int, int]:
    """Construct initial pure-state MPS and return ``(mps, sys_start, n_bath_left)``."""
    d_s = config.mps.d_system
    d_b = config.mps.d_bath
    m1 = mapping.chain1.length
    m2 = mapping.chain2.length if mapping.chain2 is not None else 0
    n_sys = config.system.n_modes

    vac_b = np.zeros(d_b, dtype=np.complex128)
    vac_b[0] = 1.0
    kets_left = [vac_b.copy() for _ in range(m1)]
    kets_right = [vac_b.copy() for _ in range(m2)]

    if config.initial_state.two_mode_squeeze_r > 0.0:
        if n_sys != 2:
            raise ValueError("TMSV initial state requires exactly 2 system modes.")
        psi_2 = _two_mode_squeezed_vacuum_ket(
            config.initial_state.two_mode_squeeze_r,
            config.initial_state.two_mode_squeeze_phi,
            d_s,
        )
        u, s, vh = np.linalg.svd(psi_2, full_matrices=False)
        keep = max(1, int(np.sum(s > config.mps.eps_trunc)))
        keep = min(keep, config.mps.chi_max)
        tensors = [k.reshape(1, d_b, 1) for k in kets_left]
        tensors.append(u[:, :keep].reshape(1, d_s, keep))
        tensors.append((s[:keep, None] * vh[:keep, :]).reshape(keep, d_s, 1))
        tensors.extend(k.reshape(1, d_b, 1) for k in kets_right)
        mps = MPS(tensors, center=m1 + 1)
    else:
        kets_sys = [_single_mode_initial_ket(m, d_s) for m in config.initial_state.modes]
        mps = MPS.from_product_state(kets_left + kets_sys + kets_right)

    return mps, m1, m1


def _build_chain_gates(
    chain: TedopaChain,
    d_b: int,
    dt: float,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Build 1-site and 2-site (half/full) propagators for a TEDOPA chain."""
    a_b = annihilation_op(d_b)
    n_b = a_b.T @ a_b
    hop_op = np.kron(a_b.T, a_b) + np.kron(a_b, a_b.T)
    s = float(chain.energy_sign)
    u1_half = np.array([expm(-0.5j * dt * s * w * n_b) for w in chain.on_site])
    u2_half = [expm(-0.5j * dt * s * t * hop_op) for t in chain.hopping]
    u2_full = [expm(-1.0j * dt * s * t * hop_op) for t in chain.hopping]
    return u1_half, u2_half, u2_full


@beartype
def run_mps_tebd(
    config: SimulationConfig,
    mapping: ThermofieldTedopaMapping | None = None,
    *,
    mps_config: MPSConfig | None = None,
) -> MPSTrajectory:
    """Evolve the coupled bosonic system + thermofield TEDOPA bath with 2nd-order TEBD.

    Parameters
    ----------
    config : SimulationConfig
        Full simulation configuration.
    mapping : ThermofieldTedopaMapping | None, optional
        Precomputed TEDOPA mapping; computed from ``config`` if omitted.
    mps_config : MPSConfig | None, optional
        Override MPS cutoff parameters (useful for convergence scans).

    Returns
    -------
    MPSTrajectory
        Reduced density matrices, quadrature moments, entanglement entropies,
        bond dimension, and truncation diagnostics.
    """
    n_sys = config.system.n_modes
    if n_sys not in (1, 2):
        raise ValueError(f"TEBD solver supports N = 1 or 2 system modes, got {n_sys}.")

    mps_cfg = mps_config if mps_config is not None else config.mps
    if mps_cfg is not config.mps:
        config = SimulationConfig(
            seed=config.seed,
            system=config.system,
            bath=config.bath,
            initial_state=config.initial_state,
            time=config.time,
            tedopa=config.tedopa,
            mps=mps_cfg,
            wigner=config.wigner,
        )

    if mapping is None:
        mapping = build_thermofield_tedopa(config.bath, config.tedopa.chain_length)

    d_s = mps_cfg.d_system
    d_b = mps_cfg.d_bath
    dt = config.time.dt
    n_steps = int(np.round(config.time.t_max / dt))
    times = np.linspace(0.0, n_steps * dt, n_steps + 1)

    mps, s0, m1 = _build_initial_mps(config, mapping)
    m2 = mapping.chain2.length if mapping.chain2 is not None else 0
    s_last = s0 + n_sys - 1

    # Precompute 1-site half-step gates.
    u1_half_sites: list[np.ndarray] = []
    u1_c1, u2h_c1, u2f_c1 = _build_chain_gates(mapping.chain1, d_b, dt)
    # Chain 1 is stored reversed: site 0 = chain[m1-1], site m1-1 = chain[0].
    u1_half_sites.extend(u1_c1[::-1])
    for j in range(n_sys):
        h_loc = single_mode_kerr_hamiltonian(
            config.system.frequencies[j],
            config.system.single_mode_squeezing[j],
            config.system.kerr[j],
            d_s,
        )
        u1_half_sites.append(expm(-0.5j * dt * h_loc))
    if mapping.chain2 is not None:
        u1_c2, u2h_c2, u2f_c2 = _build_chain_gates(mapping.chain2, d_b, dt)
        u1_half_sites.extend(u1_c2)
    else:
        u2h_c2, u2f_c2 = [], []

    # Precompute 2-site nearest-neighbor bond gates (even/odd parity sweep).
    x_s, _ = quadrature_ops(d_s)
    a_b = annihilation_op(d_b)
    q_b = a_b + a_b.T
    c_coup = config.system.bath_coupling

    bond_half: dict[int, np.ndarray] = {}
    bond_full: dict[int, np.ndarray] = {}

    # Chain 1 internal bonds (reversed indexing).
    for k in range(m1 - 1):
        site_l = m1 - 2 - k
        bond_half[site_l] = u2h_c1[k]
        bond_full[site_l] = u2f_c1[k]

    # Left system-bath bond: (m1 - 1, s0) = (c_{0,1}, a_0).
    if mapping.chain1.kappa_0 != 0.0 and c_coup[0] != 0.0:
        h_sb1 = mapping.chain1.kappa_0 * c_coup[0] * np.kron(q_b, x_s)
        bond_half[m1 - 1] = expm(-0.5j * dt * h_sb1)
        bond_full[m1 - 1] = expm(-1.0j * dt * h_sb1)

    # System-system bond for N = 2.
    if n_sys == 2:
        h_ss = pair_interaction_hamiltonian(
            config.system.hopping[0][1],
            config.system.two_mode_squeezing[0][1],
            d_s,
            d_s,
        )
        if np.any(h_ss != 0.0):
            bond_half[s0] = expm(-0.5j * dt * h_ss)
            bond_full[s0] = expm(-1.0j * dt * h_ss)

    # Right system-bath bond: (s_last, s_last + 1) = (a_{N-1}, c_{0,2}).
    if mapping.chain2 is not None and mapping.chain2.kappa_0 != 0.0 and c_coup[-1] != 0.0:
        h_sb2 = mapping.chain2.kappa_0 * c_coup[-1] * np.kron(x_s, q_b)
        bond_half[s_last] = expm(-0.5j * dt * h_sb2)
        bond_full[s_last] = expm(-1.0j * dt * h_sb2)

    # Chain 2 internal bonds.
    for k in range(m2 - 1):
        site_l = s_last + 1 + k
        bond_half[site_l] = u2h_c2[k]
        bond_full[site_l] = u2f_c2[k]

    # Cross-coupling gates for N = 2 using exact SWAP(s0, s1) brackets.
    cross_left_half: np.ndarray | None = None
    cross_right_half: np.ndarray | None = None
    if n_sys == 2:
        if mapping.chain1.kappa_0 != 0.0 and c_coup[1] != 0.0:
            h_c1 = mapping.chain1.kappa_0 * c_coup[1] * np.kron(q_b, x_s)
            cross_left_half = expm(-0.5j * dt * h_c1)
        if mapping.chain2 is not None and mapping.chain2.kappa_0 != 0.0 and c_coup[0] != 0.0:
            h_c2 = mapping.chain2.kappa_0 * c_coup[0] * np.kron(x_s, q_b)
            cross_right_half = expm(-0.5j * dt * h_c2)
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
                s_last, cross_right_half, chi_max=mps_cfg.chi_max, eps_trunc=mps_cfg.eps_trunc
            )
        mps.swap_adjacent(s0, chi_max=mps_cfg.chi_max, eps_trunc=mps_cfg.eps_trunc)

    def _record(step_idx: int) -> None:
        rho_s = mps.reduced_density_matrix_block(s0, n_sys)
        rho_out[step_idx] = rho_s
        d_v, sig_m = moments_from_rho(rho_s, n_sys, d_s)
        d_out[step_idx] = d_v
        sig_out[step_idx] = sig_m
        s_l = mps.entanglement_entropy(m1 - 1)
        s_r = mps.entanglement_entropy(s_last) if m2 > 0 else 0.0
        ent_left[step_idx] = s_l
        ent_right[step_idx] = s_r
        ent_total[step_idx] = s_l + s_r
        norms[step_idx] = mps.norm()

    d_tot_sys = d_s**n_sys
    rho_out = np.zeros((n_steps + 1, d_tot_sys, d_tot_sys), dtype=np.complex128)
    d_out = np.zeros((n_steps + 1, 2 * n_sys), dtype=np.float64)
    sig_out = np.zeros((n_steps + 1, 2 * n_sys, 2 * n_sys), dtype=np.float64)
    ent_left = np.zeros(n_steps + 1, dtype=np.float64)
    ent_right = np.zeros(n_steps + 1, dtype=np.float64)
    ent_total = np.zeros(n_steps + 1, dtype=np.float64)
    norms = np.zeros(n_steps + 1, dtype=np.float64)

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
