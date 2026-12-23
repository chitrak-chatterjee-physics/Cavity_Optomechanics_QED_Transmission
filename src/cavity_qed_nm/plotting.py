"""Publication-style plotting helpers for benchmarks and non-Markovian witnesses."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from cavity_qed_nm.pipeline import PipelineResult


def plot_benchmark_and_witnesses(
    result: PipelineResult,
    *,
    save_path: Path | None = None,
) -> Figure:
    """Create a 3-panel summary correlating Wigner negativity, divisibility, and entropy."""
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8.5), sharex=True, constrained_layout=True)

    # Panel 1: Wigner negativity volume (non-Gaussianity).
    ax = axes[0]
    if result.mps.times.size:
        ax.plot(
            result.mps.times,
            result.wigner_negativity_mode0,
            label=r"Mode 1 $\mathcal{N}_W(t)$",
            color="#1f77b4",
            lw=2.0,
        )
        if result.wigner_negativity_mode1 is not None:
            ax.plot(
                result.mps.times,
                result.wigner_negativity_mode1,
                label=r"Mode 2 $\mathcal{N}_W(t)$",
                color="#ff7f0e",
                lw=1.6,
                ls="--",
            )
    ax.set_ylabel(r"Wigner negativity $\mathcal{N}_W$")
    ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.3)

    # Panel 2: Wigner stochastic & CP-divisibility witnesses.
    ax = axes[1]
    if result.divisibility_exact is not None:
        ax.plot(
            result.divisibility_exact.times,
            result.divisibility_exact.wigner_min_eig,
            label=r"Exact $\lambda_{\min}(\mathbf{Y}_t)/\Delta t$ (Wigner)",
            color="#2ca02c",
            lw=2.0,
        )
        ax.plot(
            result.divisibility_exact.times,
            result.divisibility_exact.cp_min_eig,
            label=r"Exact $\lambda_{\min}(\mathbf{C}_{\mathrm{CP}})$ (Quantum CP)",
            color="#d62728",
            lw=1.5,
            ls="--",
        )
    if result.divisibility_tcl2 is not None:
        ax.plot(
            result.divisibility_tcl2.times,
            result.divisibility_tcl2.wigner_min_eig,
            label=r"TCL2 $\lambda_{\min}(\mathbf{D}_t)$",
            color="#9467bd",
            lw=1.3,
            ls=":",
        )
    ax.axhline(0.0, color="k", lw=0.9, ls="-", alpha=0.6)
    ax.set_ylabel(r"Divisibility witness")
    ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.3)

    # Panel 3: System–bath entanglement entropy.
    ax = axes[2]
    if result.mps.times.size:
        ax.plot(
            result.mps.times,
            result.mps.entropy_total_bath,
            label=r"Total $S_{\mathrm{ent}}(t)$",
            color="#17becf",
            lw=2.0,
        )
        ax.plot(
            result.mps.times,
            result.mps.entropy_left,
            label=r"Chain 1 bond",
            color="#7f7f7f",
            lw=1.2,
            ls="--",
        )
        if np.any(result.mps.entropy_right > 0.0):
            ax.plot(
                result.mps.times,
                result.mps.entropy_right,
                label=r"Chain 2 bond",
                color="#8c564b",
                lw=1.2,
                ls=":",
            )
    ax.set_ylabel(r"Entropy $S_{\mathrm{ent}}$ (nats)")
    ax.set_xlabel(r"Time $t$ ($\hbar = 1$)")
    ax.legend(loc="best", frameon=False)
    ax.grid(True, alpha=0.3)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200)
    return fig
