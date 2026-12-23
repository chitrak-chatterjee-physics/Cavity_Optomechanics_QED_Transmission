"""Tier 1: Exact phase-space Gaussian dynamics and TCL2 (Hu–Paz–Zhang) solver.

All formulas strictly obey ``CONVENTIONS.md``:
- ``R = (x_1, p_1, ..., x_N, p_N)^T``, ``[R_j, R_k] = i * Omega_{jk}``.
- ``sigma_{jk} = 0.5 * <{delta R_j, delta R_k}>`` (vacuum: ``0.5 * I``).
- ``H_quad = 0.5 * R^T H_R R``, ``A_S = Omega @ H_R``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from beartype import beartype
from jaxtyping import Float, jaxtyped
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from cavity_qed_nm.config import (
    BathConfig,
    InitialStateConfig,
    ModeInitConfig,
    SimulationConfig,
)
from cavity_qed_nm.constants import symplectic_form
from cavity_qed_nm.model import (
    bose_einstein,
    coupling_quadrature_vector,
    spectral_density,
    system_quadratic_matrix,
)


@dataclass(frozen=True)
class GaussianTrajectory:
    """Time series of exact Gaussian reduced moments and dynamical map blocks.

    Attributes
    ----------
    times : np.ndarray
        Time grid, shape ``(n_times,)``.
    d : np.ndarray
        First moments ``<R(t)>``, shape ``(n_times, 2*N)``.
    sigma : np.ndarray
        Covariance matrices ``sigma(t)``, shape ``(n_times, 2*N, 2*N)``.
    x_map : np.ndarray
        Cumulative Gaussian map matrix ``X(t)`` satisfying
        ``d(t) = X(t) d(0)``, shape ``(n_times, 2*N, 2*N)``.
    y_map : np.ndarray
        Cumulative added noise matrix ``Y(t)`` satisfying
        ``sigma(t) = X(t) sigma(0) X(t)^T + Y(t)``, shape ``(n_times, 2*N, 2*N)``.
    """

    times: Float[np.ndarray, " nt"]
    d: Float[np.ndarray, "nt dim"]
    sigma: Float[np.ndarray, "nt dim dim"]
    x_map: Float[np.ndarray, "nt dim dim"]
    y_map: Float[np.ndarray, "nt dim dim"]


@dataclass(frozen=True)
class TCL2Trajectory:
    """Time series from the second-order time-convolutionless (TCL2) master equation.

    Attributes
    ----------
    times : np.ndarray
        Time grid, shape ``(n_times,)``.
    d : np.ndarray
        First moments ``<R(t)>``, shape ``(n_times, 2*N)``.
    sigma : np.ndarray
        Covariance matrices ``sigma(t)``, shape ``(n_times, 2*N, 2*N)``.
    drift : np.ndarray
        Time-dependent drift generator ``A(t)``, shape ``(n_times, 2*N, 2*N)``.
    diffusion : np.ndarray
        Time-dependent diffusion matrix ``D(t)``, shape ``(n_times, 2*N, 2*N)``.
    noise_kernel : np.ndarray
        Bath noise kernel ``nu(t)``, shape ``(n_times,)``.
    dissipation_kernel : np.ndarray
        Bath dissipation kernel ``eta(t)``, shape ``(n_times,)``.
    """

    times: Float[np.ndarray, " nt"]
    d: Float[np.ndarray, "nt dim"]
    sigma: Float[np.ndarray, "nt dim dim"]
    drift: Float[np.ndarray, "nt dim dim"]
    diffusion: Float[np.ndarray, "nt dim dim"]
    noise_kernel: Float[np.ndarray, " nt"]
    dissipation_kernel: Float[np.ndarray, " nt"]


def _single_mode_moments(mode: ModeInitConfig) -> tuple[np.ndarray, np.ndarray]:
    d = np.zeros(2, dtype=np.float64)
    if mode.kind == "vacuum":
        sigma = 0.5 * np.eye(2, dtype=np.float64)
    elif mode.kind == "coherent":
        d[0] = np.sqrt(2.0) * mode.alpha_re
        d[1] = np.sqrt(2.0) * mode.alpha_im
        sigma = 0.5 * np.eye(2, dtype=np.float64)
    elif mode.kind == "thermal":
        sigma = (mode.n_th + 0.5) * np.eye(2, dtype=np.float64)
    elif mode.kind == "squeezed_vacuum":
        r = mode.r
        phi = mode.phi
        c = np.cosh(2.0 * r)
        s = np.sinh(2.0 * r)
        sigma = 0.5 * np.array(
            [[c - s * np.cos(phi), -s * np.sin(phi)], [-s * np.sin(phi), c + s * np.cos(phi)]],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"Unsupported mode initial state kind: {mode.kind!r}.")
    return d, sigma


@jaxtyped(typechecker=beartype)
def initial_gaussian_moments(
    init: InitialStateConfig,
) -> tuple[Float[np.ndarray, " dim"], Float[np.ndarray, "dim dim"]]:
    """Construct first moments ``d(0)`` and covariance matrix ``sigma(0)``.

    Supports product states of vacuum, coherent, squeezed vacuum, and thermal
    modes, as well as a two-mode squeezed vacuum (TMSV) state when
    ``init.two_mode_squeeze_r > 0`` (requires ``len(init.modes) == 2``).

    Parameters
    ----------
    init : InitialStateConfig
        Initial state configuration.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(d0, sigma0)`` with shapes ``(2*N,)`` and ``(2*N, 2*N)``.
    """
    n_modes = len(init.modes)
    if init.two_mode_squeeze_r > 0.0:
        if n_modes != 2:
            raise ValueError("two_mode_squeeze_r > 0 is only defined for N = 2 modes.")
        r = init.two_mode_squeeze_r
        phi = init.two_mode_squeeze_phi
        c = np.cosh(2.0 * r)
        s = np.sinh(2.0 * r)
        rot = np.array([[np.cos(phi), np.sin(phi)], [np.sin(phi), -np.cos(phi)]], dtype=np.float64)
        eye = np.eye(2, dtype=np.float64)
        sigma0 = 0.5 * np.block([[c * eye, s * rot], [s * rot, c * eye]])
        return np.zeros(4, dtype=np.float64), sigma0

    d0 = np.zeros(2 * n_modes, dtype=np.float64)
    sigma0 = np.zeros((2 * n_modes, 2 * n_modes), dtype=np.float64)
    for j, mode in enumerate(init.modes):
        dj, sj = _single_mode_moments(mode)
        sl = slice(2 * j, 2 * j + 2)
        d0[sl] = dj
        sigma0[sl, sl] = sj
    return d0, sigma0


@jaxtyped(typechecker=beartype)
def gaussian_wigner(
    r_points: Float[np.ndarray, "m dim"],
    d: Float[np.ndarray, " dim"],
    sigma: Float[np.ndarray, "dim dim"],
) -> Float[np.ndarray, " m"]:
    """Evaluate the ``N``-mode Gaussian Wigner function at phase-space points.

    .. math::

        W(\\mathbf{r}) = \\frac{\\exp[-\\frac{1}{2}(\\mathbf{r}-\\mathbf{d})^T
                         \\boldsymbol{\\sigma}^{-1}(\\mathbf{r}-\\mathbf{d})]}
                         {(2\\pi)^N \\sqrt{\\det\\boldsymbol{\\sigma}}}.

    Parameters
    ----------
    r_points : np.ndarray
        Phase-space coordinates, shape ``(m, 2*N)``.
    d : np.ndarray
        First moment vector, shape ``(2*N,)``.
    sigma : np.ndarray
        Positive-definite covariance matrix, shape ``(2*N, 2*N)``.

    Returns
    -------
    np.ndarray
        Wigner function values, shape ``(m,)``.
    """
    dim = d.shape[0]
    if dim % 2 != 0:
        raise ValueError(f"Phase-space dimension must be even, got {dim}.")
    n_modes = dim // 2
    sign, logdet = np.linalg.slogdet(sigma)
    if sign <= 0:
        raise ValueError("Covariance matrix must be positive definite.")
    diff = r_points - d[None, :]
    solved = np.linalg.solve(sigma, diff.T).T
    quad = np.einsum("ij,ij->i", diff, solved)
    norm = np.power(2.0 * np.pi, n_modes) * np.exp(0.5 * logdet)
    return np.asarray(np.exp(-0.5 * quad) / norm, dtype=np.float64)


@jaxtyped(typechecker=beartype)
def single_mode_gaussian_wigner_grid(
    x_grid: Float[np.ndarray, " nx"],
    p_grid: Float[np.ndarray, " np"],
    d_mode: Float[np.ndarray, " 2"],
    sigma_mode: Float[np.ndarray, "2 2"],
) -> Float[np.ndarray, "nx np"]:
    """Evaluate single-mode Gaussian Wigner function on an ``(nx, np)`` meshgrid."""
    xx, pp = np.meshgrid(x_grid, p_grid, indexing="ij")
    pts = np.stack([xx.ravel(), pp.ravel()], axis=-1)
    return np.asarray(gaussian_wigner(pts, d_mode, sigma_mode).reshape(xx.shape), dtype=np.float64)


def _gauss_legendre_bath(bath: BathConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(omega_k, g_k)`` Gauss–Legendre bath discretization on ``[0, omega_max]``."""
    nodes, weights = leggauss(bath.n_normal_modes)
    omega_k = 0.5 * bath.omega_max * (nodes + 1.0)
    domega_k = 0.5 * bath.omega_max * weights
    j_vals = spectral_density(omega_k, bath)
    g_k = np.sqrt(j_vals * domega_k)
    return omega_k, g_k


@jaxtyped(typechecker=beartype)
def exact_gaussian_normal_mode_evolution(
    config: SimulationConfig,
    times: Float[np.ndarray, " nt"],
) -> GaussianTrajectory:
    """Solve the exact quadratic system + discretized bosonic bath dynamics.

    Discretizes ``[0, omega_max]`` into ``config.bath.n_normal_modes`` Gauss–Legendre
    bath modes and evolves the joint covariance matrix via the exact symplectic
    propagator ``S(t) = exp(Omega @ H_R * t)`` (via eigendecomposition for speed
    when ``H_R`` is positive definite, falling back to ``scipy.linalg.expm``).

    Valid for arbitrary coupling strength ``alpha`` and temperature ``T >= 0``
    whenever ``config.system.is_gaussian`` is ``True``.
    """
    if not config.system.is_gaussian:
        raise ValueError("Exact Gaussian evolution requires all Kerr terms chi_j == 0.")

    n_sys = config.system.n_modes
    d_sys = 2 * n_sys
    d0_sys, sigma0_sys = initial_gaussian_moments(config.initial_state)

    omega_k, g_k = _gauss_legendre_bath(config.bath)
    n_bath = len(omega_k)
    d_tot = d_sys + 2 * n_bath

    h_sys = system_quadratic_matrix(config.system)
    c_r = coupling_quadrature_vector(config.system)

    h_tot = np.zeros((d_tot, d_tot), dtype=np.float64)
    h_tot[:d_sys, :d_sys] = h_sys
    for k in range(n_bath):
        idx_x = d_sys + 2 * k
        idx_p = idx_x + 1
        h_tot[idx_x, idx_x] = omega_k[k]
        h_tot[idx_p, idx_p] = omega_k[k]
        # H_int = A_S * sum_k g_k (b_k + b_k^dag) = A_S * sum_k sqrt(2) g_k x_{B,k}.
        v_col = np.sqrt(2.0) * g_k[k] * c_r
        h_tot[:d_sys, idx_x] = v_col
        h_tot[idx_x, :d_sys] = v_col

    omega_tot = symplectic_form(n_sys + n_bath)
    gen = omega_tot @ h_tot

    n_th = bose_einstein(omega_k, config.bath.temperature)
    bath_var = np.repeat(n_th + 0.5, 2)
    sigma0_bath = np.diag(bath_var)

    # Diagonalize gen once when well-conditioned, otherwise use expm per step.
    nt = times.shape[0]
    d_traj = np.zeros((nt, d_sys), dtype=np.float64)
    sigma_traj = np.zeros((nt, d_sys, d_sys), dtype=np.float64)
    x_map = np.zeros((nt, d_sys, d_sys), dtype=np.float64)
    y_map = np.zeros((nt, d_sys, d_sys), dtype=np.float64)

    use_eig = False
    eigvals: np.ndarray | None = None
    eigvecs: np.ndarray | None = None
    eigvecs_inv: np.ndarray | None = None
    try:
        vals, vecs = np.linalg.eig(gen)
        cond = np.linalg.cond(vecs)
        if np.isfinite(cond) and cond < 1e10:
            eigvals = vals
            eigvecs = vecs
            eigvecs_inv = np.linalg.inv(vecs)
            use_eig = True
    except np.linalg.LinAlgError:
        use_eig = False

    for i, t in enumerate(times):
        if t == 0.0:
            s_t = np.eye(d_tot, dtype=np.float64)
        elif use_eig and eigvals is not None and eigvecs is not None and eigvecs_inv is not None:
            s_complex = (eigvecs * np.exp(eigvals * t)) @ eigvecs_inv
            if float(np.max(np.abs(s_complex.imag))) > 1e-9:
                s_t = expm(gen * t)
            else:
                s_t = np.asarray(s_complex.real, dtype=np.float64)
        else:
            s_t = expm(gen * t)

        s_ss = s_t[:d_sys, :d_sys]
        s_sb = s_t[:d_sys, d_sys:]
        y_t = (s_sb * bath_var[None, :]) @ s_sb.T
        y_t = 0.5 * (y_t + y_t.T)

        d_traj[i] = s_ss @ d0_sys
        sig = s_ss @ sigma0_sys @ s_ss.T + y_t
        sigma_traj[i] = 0.5 * (sig + sig.T)
        x_map[i] = s_ss
        y_map[i] = y_t

    _ = sigma0_bath  # explicitly matches diagonal bath_var above
    return GaussianTrajectory(times=times, d=d_traj, sigma=sigma_traj, x_map=x_map, y_map=y_map)


@jaxtyped(typechecker=beartype)
def tcl2_memory_kernels(
    tau: Float[np.ndarray, " n"],
    bath: BathConfig,
) -> tuple[Float[np.ndarray, " n"], Float[np.ndarray, " n"]]:
    """Compute TCL2 bath noise ``nu(tau)`` and dissipation ``eta(tau)`` kernels.

    .. math::

        \\nu(\\tau) = \\int_0^{\\omega_{\\max}} d\\omega\\,
                      J(\\omega)\\coth\\!\\left(\\frac{\\omega}{2T}\\right)\\cos(\\omega\\tau),
        \\qquad
        \\eta(\\tau) = \\int_0^{\\omega_{\\max}} d\\omega\\,
                      J(\\omega)\\sin(\\omega\\tau).

    Parameters
    ----------
    tau : np.ndarray
        Time delays ``tau >= 0``, shape ``(n,)``.
    bath : BathConfig
        Bath parameters.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(nu, eta)`` each of shape ``(n,)``.
    """
    nodes, weights = leggauss(min(bath.n_quad_grid, 1024))
    w = 0.5 * bath.omega_max * (nodes + 1.0)
    dw = 0.5 * bath.omega_max * weights
    j_w = spectral_density(w, bath)
    n_w = bose_einstein(w, bath.temperature)
    coth_w = 2.0 * n_w + 1.0

    wt_nu = j_w * coth_w * dw
    wt_eta = j_w * dw
    phase = np.outer(tau, w)
    nu = np.cos(phase) @ wt_nu
    eta = np.sin(phase) @ wt_eta
    return nu, eta


@jaxtyped(typechecker=beartype)
def solve_tcl2(
    config: SimulationConfig,
    times: Float[np.ndarray, " nt"],
) -> TCL2Trajectory:
    """Solve the weak-coupling TCL2 (Hu–Paz–Zhang) Gaussian master equation.

    Computes time-dependent drift ``A(t)`` and diffusion ``D(t)`` matrices from
    the exact second-order time-convolutionless generator and integrates:

    .. math::

        \\dot{\\mathbf{d}} = \\mathbf{A}(t)\\mathbf{d}, \\qquad
        \\dot{\\boldsymbol{\\sigma}} = \\mathbf{A}(t)\\boldsymbol{\\sigma}
                                      + \\boldsymbol{\\sigma}\\mathbf{A}(t)^T + \\mathbf{D}(t).

    Parameters
    ----------
    config : SimulationConfig
        Full simulation configuration (must satisfy ``system.is_gaussian``).
    times : np.ndarray
        Strictly increasing output time grid starting at ``0.0``, shape ``(nt,)``.

    Returns
    -------
    TCL2Trajectory
        Moments, generators ``A(t)``, ``D(t)``, and kernels ``nu(t)``, ``eta(t)``.
    """
    if not config.system.is_gaussian:
        raise ValueError("TCL2 Gaussian solver requires all Kerr terms chi_j == 0.")
    if times.ndim != 1 or times.shape[0] < 2:
        raise ValueError("times must be a 1D array with at least 2 entries.")
    if times[0] != 0.0 or np.any(np.diff(times) <= 0.0):
        raise ValueError("times must start at 0.0 and be strictly increasing.")

    n_sys = config.system.n_modes
    d_sys = 2 * n_sys
    omega_s = symplectic_form(n_sys)
    h_sys = system_quadratic_matrix(config.system)
    a_s = omega_s @ h_sys
    c_r = coupling_quadrature_vector(config.system)
    u = omega_s @ c_r

    t_max = float(times[-1])
    n_fine = max(int(np.ceil(t_max / config.time.tcl2_dt)) + 1, 51)
    s_grid = np.linspace(0.0, t_max, n_fine)
    ds = s_grid[1] - s_grid[0]
    nu_s, eta_s = tcl2_memory_kernels(s_grid, config.bath)

    # Precompute interaction-picture coupling vectors on the fine grid.
    # A_S(-s) = c_R^T exp(-A_S s) R = v(s)^T R, w(s) = Omega v(s).
    v_s = np.zeros((n_fine, d_sys), dtype=np.float64)
    w_s = np.zeros((n_fine, d_sys), dtype=np.float64)
    for idx, s in enumerate(s_grid):
        exp_neg = expm(-a_s * s)
        v_vec = exp_neg.T @ c_r
        v_s[idx] = v_vec
        w_s[idx] = omega_s @ v_vec

    # Cumulative trapezoidal integrals of eta(s)*v(s) and nu(s)*w(s).
    f_eta = eta_s[:, None] * v_s
    f_nu = nu_s[:, None] * w_s
    cum_eta = np.zeros_like(f_eta)
    cum_nu = np.zeros_like(f_nu)
    cum_eta[1:] = np.cumsum(0.5 * (f_eta[:-1] + f_eta[1:]) * ds, axis=0)
    cum_nu[1:] = np.cumsum(0.5 * (f_nu[:-1] + f_nu[1:]) * ds, axis=0)

    def _generators_at(t: float) -> tuple[np.ndarray, np.ndarray]:
        pos = float(np.clip(t, 0.0, t_max))
        vec_eta = np.array([np.interp(pos, s_grid, cum_eta[:, k]) for k in range(d_sys)])
        vec_nu = np.array([np.interp(pos, s_grid, cum_nu[:, k]) for k in range(d_sys)])
        a_t = a_s - 2.0 * np.outer(u, vec_eta)
        d_t = np.outer(u, vec_nu) + np.outer(vec_nu, u)
        return a_t, 0.5 * (d_t + d_t.T)

    d0, sigma0 = initial_gaussian_moments(config.initial_state)
    y0 = np.concatenate([d0, sigma0.ravel()])

    def _rhs(t: float, y: np.ndarray) -> np.ndarray:
        d_vec = y[:d_sys]
        sig = y[d_sys:].reshape(d_sys, d_sys)
        a_t, d_t = _generators_at(t)
        dd = a_t @ d_vec
        dsig = a_t @ sig + sig @ a_t.T + d_t
        return np.concatenate([dd, dsig.ravel()])

    sol = solve_ivp(
        _rhs,
        (0.0, t_max),
        y0,
        t_eval=times,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(f"TCL2 integration failed: {sol.message}")

    nt = times.shape[0]
    d_out = sol.y[:d_sys, :].T.copy()
    sig_out = sol.y[d_sys:, :].T.reshape(nt, d_sys, d_sys).copy()
    sig_out = 0.5 * (sig_out + np.swapaxes(sig_out, -1, -2))

    drift_out = np.zeros((nt, d_sys, d_sys), dtype=np.float64)
    diff_out = np.zeros((nt, d_sys, d_sys), dtype=np.float64)
    for i, t in enumerate(times):
        drift_out[i], diff_out[i] = _generators_at(float(t))

    nu_out = np.interp(times, s_grid, nu_s)
    eta_out = np.interp(times, s_grid, eta_s)

    return TCL2Trajectory(
        times=times,
        d=d_out,
        sigma=sig_out,
        drift=drift_out,
        diffusion=diff_out,
        noise_kernel=nu_out,
        dissipation_kernel=eta_out,
    )
