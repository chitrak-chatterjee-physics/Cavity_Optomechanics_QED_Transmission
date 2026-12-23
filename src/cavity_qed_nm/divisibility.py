"""Non-Markovianity witnesses: Wigner stochastic vs. quantum CP-divisibility.

For an infinitesimal Gaussian intermediate map
``sigma(t + dt) = X_t sigma(t) X_t^T + Y_t`` in the convention of ``CONVENTIONS.md``
(``sigma_vac = 0.5 * I``, ``[R_j, R_k] = i * Omega_{jk}``):

- **Classical Wigner stochastic divisibility:** ``Y_t >= 0``
- **Quantum CP-divisibility:** ``Y_t + (i/2) * (Omega - X_t Omega X_t^T) >= 0``
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from beartype import beartype
from jaxtyping import Float, jaxtyped

from cavity_qed_nm.constants import assert_real_residual, symplectic_form


@dataclass(frozen=True)
class DivisibilityDiagnostics:
    """Time series of divisibility witnesses and integrated non-Markovianity measures.

    Attributes
    ----------
    times : np.ndarray
        Time points at which witnesses are evaluated, shape ``(n,)``.
    wigner_min_eig : np.ndarray
        Minimum eigenvalue of the added-noise matrix ``Y_t`` (or rate ``D(t)``).
    cp_min_eig : np.ndarray
        Minimum eigenvalue of the Hermitian CP-divisibility matrix
        ``Y_t + (i/2)(Omega - X_t Omega X_t^T)`` (or rate matrix ``C_CP(t)``).
    wigner_measure : float
        Integrated violation ``integral max(0, -lambda_min^W(t)) dt``.
    cp_measure : float
        Integrated violation ``integral max(0, -lambda_min^CP(t)) dt``.
    """

    times: Float[np.ndarray, " n"]
    wigner_min_eig: Float[np.ndarray, " n"]
    cp_min_eig: Float[np.ndarray, " n"]
    wigner_measure: float
    cp_measure: float


@jaxtyped(typechecker=beartype)
def min_uncertainty_eigenvalue(
    sigma: Float[np.ndarray, "dim dim"],
) -> float:
    """Return the minimum eigenvalue of ``sigma + (i/2) * Omega``.

    A covariance matrix represents a physical quantum state iff the result is
    ``>= 0`` (within numerical tolerance).
    """
    dim = sigma.shape[0]
    if dim % 2 != 0 or sigma.shape[1] != dim:
        raise ValueError(f"sigma must be square with even dimension, got {sigma.shape}.")
    omega = symplectic_form(dim // 2)
    mat = 0.5 * (sigma + sigma.T) + 0.5j * omega
    eigvals = np.linalg.eigvalsh(mat)
    return float(np.min(assert_real_residual(eigvals, name="uncertainty_eigvals")))


@jaxtyped(typechecker=beartype)
def symplectic_eigenvalues(
    sigma: Float[np.ndarray, "dim dim"],
) -> Float[np.ndarray, " n_modes"]:
    """Compute the ``N`` symplectic eigenvalues ``nu_k >= 1/2`` of ``sigma``."""
    dim = sigma.shape[0]
    if dim % 2 != 0 or sigma.shape[1] != dim:
        raise ValueError(f"sigma must be square with even dimension, got {sigma.shape}.")
    omega = symplectic_form(dim // 2)
    eigvals = np.linalg.eigvals(1j * omega @ sigma)
    nu = np.sort(np.abs(eigvals.real))
    # Eigenvalues come in +/- nu_k pairs; take one from each pair.
    return nu[1::2]


@jaxtyped(typechecker=beartype)
def gaussian_logarithmic_negativity(
    sigma: Float[np.ndarray, "4 4"],
) -> float:
    """Compute two-mode Gaussian logarithmic negativity ``E_N = max(0, -log2(2 * nu_min_pt))``."""
    # Partial transpose flips p_2 -> -p_2 (index 3).
    pt = np.diag([1.0, 1.0, 1.0, -1.0])
    sigma_pt = pt @ sigma @ pt
    nu_min = float(np.min(symplectic_eigenvalues(sigma_pt)))
    return float(max(0.0, -np.log2(2.0 * nu_min)))


@jaxtyped(typechecker=beartype)
def extract_intermediate_map(
    x_t: Float[np.ndarray, "dim dim"],
    y_t: Float[np.ndarray, "dim dim"],
    x_next: Float[np.ndarray, "dim dim"],
    y_next: Float[np.ndarray, "dim dim"],
) -> tuple[Float[np.ndarray, "dim dim"], Float[np.ndarray, "dim dim"]]:
    """Extract intermediate Gaussian map ``(X_{t,t+dt}, Y_{t,t+dt})``.

    From ``(X(t), Y(t))`` and ``(X(t+dt), Y(t+dt))``:

    .. math::

        \\mathbf{X}_{t,t+dt} = \\mathbf{X}(t+dt)\\mathbf{X}(t)^{-1}, \\qquad
        \\mathbf{Y}_{t,t+dt} = \\mathbf{Y}(t+dt)
                               - \\mathbf{X}_{t,t+dt}\\mathbf{Y}(t)\\mathbf{X}_{t,t+dt}^T.
    """
    x_step = np.linalg.solve(x_t.T, x_next.T).T
    y_step = y_next - x_step @ y_t @ x_step.T
    y_step = 0.5 * (y_step + y_step.T)
    return x_step, y_step


@jaxtyped(typechecker=beartype)
def divisibility_from_generators(
    times: Float[np.ndarray, " nt"],
    drift: Float[np.ndarray, "nt dim dim"],
    diffusion: Float[np.ndarray, "nt dim dim"],
) -> DivisibilityDiagnostics:
    """Evaluate Wigner stochastic and quantum CP-divisibility rate witnesses.

    For ``dot(sigma) = A(t) sigma + sigma A(t)^T + D(t)``:
    - Wigner stochastic divisibility holds iff ``D(t) >= 0``.
    - Quantum CP-divisibility holds iff
      ``C_CP(t) = D(t) - (i/2) (A(t) Omega + Omega A(t)^T) >= 0``.
    """
    nt, dim, _ = drift.shape
    omega = symplectic_form(dim // 2)
    w_eig = np.zeros(nt, dtype=np.float64)
    cp_eig = np.zeros(nt, dtype=np.float64)

    for i in range(nt):
        d_mat = 0.5 * (diffusion[i] + diffusion[i].T)
        a_mat = drift[i]
        c_cp = d_mat - 0.5j * (a_mat @ omega + omega @ a_mat.T)
        c_cp = 0.5 * (c_cp + c_cp.conj().T)
        w_eig[i] = float(np.min(np.linalg.eigvalsh(d_mat)))
        cp_eig[i] = float(np.min(np.linalg.eigvalsh(c_cp)))

    w_viol = np.maximum(0.0, -w_eig)
    cp_viol = np.maximum(0.0, -cp_eig)
    w_meas = float(np.trapezoid(w_viol, times))
    cp_meas = float(np.trapezoid(cp_viol, times))

    return DivisibilityDiagnostics(
        times=times,
        wigner_min_eig=w_eig,
        cp_min_eig=cp_eig,
        wigner_measure=w_meas,
        cp_measure=cp_meas,
    )


@jaxtyped(typechecker=beartype)
def divisibility_from_maps(
    times: Float[np.ndarray, " nt"],
    x_map: Float[np.ndarray, "nt dim dim"],
    y_map: Float[np.ndarray, "nt dim dim"],
    *,
    normalize_by_dt: bool = True,
) -> DivisibilityDiagnostics:
    """Evaluate Wigner stochastic and CP-divisibility from cumulative maps ``(X(t), Y(t))``.

    Returns diagnostics at midpoints (length ``nt - 1``). When
    ``normalize_by_dt=True``, eigenvalues are divided by ``dt`` so they represent
    rates directly comparable to ``divisibility_from_generators``.
    """
    nt, dim, _ = x_map.shape
    if nt < 2:
        raise ValueError("Need at least 2 time steps to extract intermediate maps.")
    omega = symplectic_form(dim // 2)
    t_mid = 0.5 * (times[:-1] + times[1:])
    dt_arr = np.diff(times)

    w_eig = np.zeros(nt - 1, dtype=np.float64)
    cp_eig = np.zeros(nt - 1, dtype=np.float64)
    for i in range(nt - 1):
        x_step, y_step = extract_intermediate_map(x_map[i], y_map[i], x_map[i + 1], y_map[i + 1])
        cp_mat = y_step + 0.5j * (omega - x_step @ omega @ x_step.T)
        cp_mat = 0.5 * (cp_mat + cp_mat.conj().T)
        scale = 1.0 / dt_arr[i] if normalize_by_dt else 1.0
        w_eig[i] = float(np.min(np.linalg.eigvalsh(y_step))) * scale
        cp_eig[i] = float(np.min(np.linalg.eigvalsh(cp_mat))) * scale

    w_viol = np.maximum(0.0, -w_eig)
    cp_viol = np.maximum(0.0, -cp_eig)
    if normalize_by_dt:
        w_meas = float(np.sum(w_viol * dt_arr))
        cp_meas = float(np.sum(cp_viol * dt_arr))
    else:
        w_meas = float(np.sum(w_viol))
        cp_meas = float(np.sum(cp_viol))

    return DivisibilityDiagnostics(
        times=t_mid,
        wigner_min_eig=w_eig,
        cp_min_eig=cp_eig,
        wigner_measure=w_meas,
        cp_measure=cp_meas,
    )
