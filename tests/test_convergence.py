"""Tests for the convergence study helper and plotting routine."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from cavity_qed_nm import load_config
from cavity_qed_nm.config import MPSConfig, TedopaConfig, TimeConfig
from cavity_qed_nm.convergence import run_convergence_study
from cavity_qed_nm.plotting import plot_convergence_study


def test_convergence_study_runs_and_plots(tmp_path: Path) -> None:
    cfg = load_config(Path("configs/convergence_study.yaml"))
    cfg_fast = replace(
        cfg,
        bath=replace(cfg.bath, n_quad_grid=200, n_normal_modes=30),
        time=TimeConfig(t_max=0.2, dt=0.1, tcl2_dt=0.02),
        tedopa=TedopaConfig(chain_length=3),
        mps=MPSConfig(d_system=5, d_bath=3, chi_max=10, eps_trunc=1e-9),
    )
    study = run_convergence_study(
        cfg_fast,
        d_system_values=(4, 5),
        d_bath_values=(2, 3),
        chain_lengths=(2, 3),
        chi_max_values=(4, 8),
        dt_values=(0.1, 0.05),
    )
    assert set(study.sweeps) == {"d_system", "d_bath", "chain_length", "chi_max", "dt"}
    assert study.lieb_robinson_m >= 1
    assert study.sweeps["d_system"].values.tolist() == [4.0, 5.0]
    assert study.sweeps["dt"].max_d_errors[1] <= study.sweeps["dt"].max_d_errors[0]

    out_png = tmp_path / "convergence.png"
    fig = plot_convergence_study(study, save_path=out_png)
    plt.close(fig)
    assert out_png.exists() and out_png.stat().st_size > 0


def test_convergence_study_rejects_nonzero_kerr() -> None:
    cfg = load_config(Path("configs/non_markovian_kerr.yaml"))
    with pytest.raises(ValueError, match="chi_j == 0"):
        run_convergence_study(cfg)
